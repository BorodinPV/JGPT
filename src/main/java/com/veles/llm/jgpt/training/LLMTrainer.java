package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.GpuHalfBuffer;
import com.veles.llm.jgpt.GpuIntBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.cuda.GpuTensor;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.BlockActivationCacheDevice;
import com.veles.llm.jgpt.model.GPTModel;
import com.veles.llm.jgpt.ops.GpuWorkspaceCleanup;
import com.veles.llm.jgpt.util.DebugGpuTrain;
import com.veles.llm.jgpt.util.LogFmt;

import java.io.IOException;
import java.nio.IntBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Trainer: forward, CE loss, градиент по logits, backward через LM head, AdamW, clipping.
 * Поддерживается {@link TrainingConfig#accumulationSteps}: CE и backward с provisional-знаменателем
 * {@code batch × seq × accum}, шаг оптимизатора после N микробатчей. Градиенты окна — global token-mean
 * по валидным токенам ({@code × windowDenom / N_valid}); неполная группа в конце эпохи покрывается тем же
 * rescale (отдельная поправка {@code accum / r} не нужна).
 *
 * <p><b>Скаляр CE:</b> host и sync-device ветки возвращают среднее по валидным токенам микробатча.
 * Full-vocab device путь горячего цикла копит сумму {@code -log p} и число токенов на GPU и читает их
 * один раз на окно accumulation. Лог шага — token-mean по окну. Множитель для ∂logits:
 * {@code lossScale / (batch × seq × accum)} (см. {@link LlmTrainerCrossEntropy#ceFusedGradScaleOverTotal()}).
 */
public final class LLMTrainer {

    private static final Logger log = LoggerFactory.getLogger(LLMTrainer.class);


    /**
     * После GPU-инференса вне шага обучения (промежуточная генерация, и т.п.): тот же сброс, что
     * после {@code generateGpuKv}, иначе первый следующий train-step иногда даёт нечисловые градиенты при том же
     * потоке CUDA и decoder graphs.
     */
    void synchronizeTrainingPipelineAfterGpuAuxiliaryInfer(String reason) {
        if (!model.isGpuResident() || !TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        model.prepareForTrainingAfterInteractiveGeneration();
        sampledTrainCandidatesPerRow = 0;
        /* Инвариант перед train: не тащить ∂ параметров и pending с инференса (KV/CE gradScale=0 всё равно могут
         * оставить мусор на путях fusion). Затем барьер stream — см. Коммент к overflow после eval. */
        model.zeroGradParameters();
        model.zeroGpuTrainableParameterGrads();
        gpuTrainableParamGradsKnownClean = true;
        GpuPendingGradients.clearAllPendingGpuBuffers();
        GpuWorkspaceCleanup.releaseAllGpuWorkspacesThreadLocal();
        log.info("{} перед purge ThreadLocal пула", LogFmt.badge("VRAM"));
        BlockActivationCacheDevice.purgeThreadLocalPool();
        TensorOpsGPU.synchronizeStream();
        TensorOpsGPU.drainDeferredGpuBuffers();
        /* После eval/sample infer: trim async memory pools — иначе фрагментация и задержка возврата блоков после
         * cudaFreeAsync часто дают ложный OOM на следующем cudaMallocAsync/cudaMalloc. */
        TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
        if (fp16Matmul && dynamicLossScaler != null) {
            dynamicLossScaler.resetConsecutiveNonOverflowAfterAuxiliaryGpuWork();
            if (LlmTrainerGpuUtils.fp16AuxSoftenScaleAfterInfer()) {
                float s0 = dynamicLossScaler.getScale();
                dynamicLossScaler.softenScaleAfterAuxiliaryGpuWork(reason);
                float s1 = dynamicLossScaler.getScale();
                if (DebugGpuTrain.isEnabled()) {
                    LlmTrainerDebugLog.b39372(
                            "H_aux_soften",
                            "LLMTrainer.synchronizeTrainingPipelineAfterGpuAuxiliaryInfer",
                            "post_fp16_soften",
                            "{\"globalStep\":"
                                    + globalStep
                                    + ",\"reason\":\""
                                    + LlmTrainerDebugLog.jsonEsc(reason)
                                    + "\",\"scaleBefore\":"
                                    + s0
                                    + ",\"scaleAfter\":"
                                    + s1
                                    + "}");
                }
            }
        }
        if (DebugGpuTrain.isEnabled()) {
            LlmTrainerDebugLog.b39372(
                    "H_aux_fence",
                    "LLMTrainer",
                    "post_aux_infer_reset",
                    "{\"globalStep\":"
                            + globalStep
                            + ",\"reason\":\""
                            + LlmTrainerDebugLog.jsonEsc(reason)
                            + "\"}");
        }
    }

    /**
     * После завершения сегмента обучения (например между книгами в цепочке): освобождает VRAM тренера и модели до выхода из
     * области видимости, чтобы не полагаться на {@code finalize} у {@link GpuTensor}/{@link GpuFloatBuffer}.
     */
    public void releaseGpuResourcesAfterBook() {
        if (TensorOpsGPU.isGpuAvailable()) {
            TensorOpsGPU.synchronizeStream();
        }
        GpuPendingGradients.cleanupThreadLocal();
        GpuWorkspaceCleanup.releaseAllGpuWorkspacesThreadLocal();
        optimizer.releaseGpuMomentBuffers();
        if (ceTargetsDevice != null) {
            ceTargetsDevice.close();
            ceTargetsDevice = null;
            ceTargetsCapRows = 0;
        }
        LlmTrainerCrossEntropy.freeCeTargetRing(this);
        if (sampledCandidateIdsDevice != null) {
            sampledCandidateIdsDevice.close();
            sampledCandidateIdsDevice = null;
            sampledCandidateIdsCapElems = 0;
        }
        if (sampledCandidateLogitsDevice != null) {
            sampledCandidateLogitsDevice.close();
            sampledCandidateLogitsDevice = null;
        }
        if (sampledCandidateGradDevice != null) {
            sampledCandidateGradDevice.close();
            sampledCandidateGradDevice = null;
            sampledCandidateFloatCapElems = 0;
        }
        sampledTrainCandidatesPerRow = 0;
        model.clearSampledTrainLossGrad();
        model.closeGpuResidentWeights();
        if (TensorOpsGPU.isGpuAvailable()) {
            TensorOpsGPU.synchronizeStream();
            TensorOpsGPU.drainDeferredGpuBuffers();
            TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
            TensorOpsGPU.cleanupCudaThreadResources();
        }
        if (DebugGpuTrain.isEnabled()) {
            LlmTrainerDebugLog.b39372(
                    "H_book_handoff",
                    "LLMTrainer.releaseGpuResourcesAfterBook",
                    "after_book_cleanup",
                    "{}");
        }
    }

    final GPTModel model;
    final TrainingConfig config;
    final DataLoader dataLoader;
    /**
     * Отдельный hold-out для; {@code null} — как раньше, eval идёт по батчам train-loader
     * (с сохранением/восстановлением индекса).
     */
    final DataLoader evalDataLoader;
    final AdamOptimizer optimizer;
    int globalStep;
    float bestLoss;
    /** Метаданные последнего eval (шаг 3): способ выборки, число батчей, токенов — для сопоставимости best_loss. */
    String lastEvalSampling = "";
    int lastEvalBatches;
    long lastEvalTokens;
    /** Идентичность validation (размер/seed/доля) — для сопоставимости best_loss при resume. */
    String lastEvalValIdentity = "";
    /** Метод eval, которым получен текущий bestLoss; null — ещё не установлен (принять текущий). */
    String bestLossEvalSampling;
    /**
     * Линия отсчёта для внешнего graceful shutdown ({@code AllBooksTrain}): после загрузки чекпоинта совпадает с
     * {@link #globalStep}; после {@link #restartOptimizerScheduleForNewPlan} и {@link #resetGlobalStep} — с текущим
     * {@code globalStep} (обычно 0). Иначе сравнение «прогресс после restart_schedule» с устаревшим шагом из файла
     * даёт ложное «нет прогресса» и не обновляет {@code checkpoint_final.bin}.
     */
    int shutdownProgressBaselineStep = 0;
    /**
     * После {@link #loadCheckpoint}: с какого индекса эпохи (0-based) начинать внешний цикл в {@link #train()}.
     * В чекпоинт пишется {@link #pendingCheckpointEpochIndex} — номер эпохи для следующего запуска после
     * полного завершения эпохи {@code epoch} это {@code epoch + 1}; внутри незавершённой эпохи — {@code epoch}.
     */
    int loadedResumeEpochIndex = 0;

    /** Значение, сериализуемое в следующий {@link #saveCheckpoint(String)} (см. {@link #loadedResumeEpochIndex}). */
    int pendingCheckpointEpochIndex = 0;

    /**
     * Индекс первой последовательности текущего батча в {@link DataLoader} ({@link DataLoader#getCurrentIndex()}),
     * сериализуется в v4-чекпоинт.
     */
    int pendingCheckpointDataLoaderIndex = 0;

    /** После {@link #loadCheckpoint} (v3/v4): смещение внутри эпохи для первого прохода {@link #train()}. */
    int loadedResumeDataLoaderIndex = 0;

    /**
     * После загрузки v3/v4: на первой итерации внешнего цикла повторить {@link DataLoader#shuffle()} столько раз,
     * как при полном прогоне от начала до старта сохранённой эпохи (детерминированный {@code Random(42)}).
     */
    boolean resumeReplayCheckpointShuffles = false;

    final List<Tensor> parameters;
    /** Всего шагов оптимизатора за всё обучение: {@code epochs × ceil(numBatches / accumulationSteps)}. */
    final int totalTrainingSteps;
    /** Линейный warmup: шаги {@code 1 … warmupSteps}, доля от {@link TrainingConfig#warmupRatio}. */
    final int warmupSteps;

    /**
     * При FP16 matmul не {@code null}: динамический loss scale (overflow → уменьшить, серия успешных шагов →
     * увеличить). При обучении без FP16 matmul — {@code null}.
     */
    final DynamicLossScaler dynamicLossScaler;
    /** Ранний выход после N шагов оптимизатора (env {@code JGPT_EXIT_AFTER_STEP}). */
    final int exitAfterOptimizerSteps;
    /**
     * Периодический вызов {@link TensorOpsGPU#cudaTrimDeviceMemoryPoolsBestEffort()} каждые N успешных шагов
     * оптимизатора (см. цикл в {@link #train()}). Env {@code JGPT_CUDA_TRIM_EVERY_STEPS}; {@code 0} — выкл.
     * Канонический GPU-train: по умолчанию выкл.
     */
    final int cudaTrimEveryOptimizerSteps;

    /**
     * Периодический purge активационных кэшей / ThreadLocal пулов. Env {@code JGPT_VRAM_CLEANUP_EVERY_STEPS};
     * {@code 0} — выкл. Канонический GPU-train: по умолчанию выкл. Барьеры после eval/sample остаются.
     */
    final int vramCleanupEveryOptimizerSteps;

    /**
     * Кэш {@link TensorOpsGPU#useFp16Matmul()} на время жизни тренера (не меняется без перезапуска JVM).
     */
    final boolean fp16Matmul;

    /**
     * {@code JGPT_CE_ASYNC}: только тестовый harness (старый per-micro async CE с двумя sync).
     * Горячий цикл full-vocab device CE этот флаг не смотрит: цели уходят H2D async, loss копится на GPU,
     * один sync и D2H — на границе окна accumulation.
     */
    final boolean ceAsyncDevice;
    /** {@code JGPT_FP16_DYNAMIC_RESET_EACH_EPOCH}: сброс loss scale в начале каждой эпохи. */
    final boolean fp16DynamicResetEachEpoch;

    /** Плановый номер шага ({@code globalStep + 1}) для агрегирования повторных overflow до успешного шага. */
    int overflowLogPlannedStepKey = -1;
    int overflowSkipRepeatCount;

    /** Переиспользуемый device-буфер int32 для CE (device logits path). Один: копии идут в один стрим. */
    GpuIntBuffer ceTargetsDevice;
    int ceTargetsCapRows;
    int[] ceHostTargetScratch;
    /** Pinned host-кольцо целей, длина = accumulation steps. Слот живёт до sync окна. */
    long[] ceTargetHostPinned;
    IntBuffer[] ceTargetHostView;
    int ceTargetRingSlots;
    int ceTargetRingRows;
    GpuIntBuffer sampledCandidateIdsDevice;
    int sampledCandidateIdsCapElems;
    GpuFloatBuffer sampledCandidateLogitsDevice;
    GpuFloatBuffer sampledCandidateGradDevice;
    int sampledCandidateFloatCapElems;
    int[] sampledCandidateIdsHostScratch;
    int[] sampledSharedNegativeScratch;
    /** Число кандидатов на строку после (для CE без повторной подготовки). */
    int sampledTrainCandidatesPerRow;

    /** Скрач ∂logits для fused CE в (градиент не используется, {@code gradScale=0}). */
    float[] evalCeGradScratch;

    /**
     * После: ∂ обучаемых параметров на VRAM гарантированно нули.
     * Сбрасывается в (хостовый Adam без zeroGpuGrads) и при первом запуске.
     */
    boolean gpuTrainableParamGradsKnownClean;

    /** Переиспользуемые массивы для (без аллокации на шаг). */
    GpuFloatBuffer[] nonFiniteParamBufsScratch = new GpuFloatBuffer[0];
    int[] nonFiniteParamLensScratch = new int[0];

    /** Переиспользуемые массивы для sumSquares по GPU grad-буферам (без аллокации на шаг). */
    long[] sumSqPtrsScratch = new long[0];
    int[] sumSqLensScratch = new int[0];

    /** Scratch-список тензоров для FP16 unscale logits (размер <= 1, alloc пропускается если ещё нет). */
    final List<Tensor> logitsOnlyScratch = new ArrayList<>(1);

    /**
     * Если задано: после синхронного v2-чекпоинта запись model_*.bin и токенизатора уходит в фон
     * (снимок весов клонируется на heap до возврата из {@link #saveCheckpoint}).
     */
    final boolean checkpointAsyncIo;
    /** Очередь на один поток; цепочка {@link #checkpointIoTail} сохраняет порядок записей. */
    final ExecutorService checkpointIoExecutor;
    volatile CompletableFuture<Void> checkpointIoTail = CompletableFuture.completedFuture(null);

    /** Глобальная L2-норма градиентов после unscale, до/с клипом (последний успешный шаг). */
    float lastGlobalGradNorm;

    final TrainingEventCallback trainingEventCallback;
    /** {@code state/stats.json} для {@code dashboard.html}; {@code null} при {@code JGPT_STATS_JSON=0}. */
    final TrainingStatsWriter trainingStatsWriter;
    /** Запрос на выход из {@link #train()} для смены пресета супервизором. */
    volatile boolean supervisedStopRequested;
    /** {@code true}, если последний {@link #train()} вышел из‑за {@link #requestSupervisedStop()}. */
    volatile boolean exitedDueToSupervisorRequest;

    public LLMTrainer(GPTModel model, TrainingConfig config, DataLoader dataLoader) {
        this(model, config, dataLoader, null, null, null);
    }

    /**
     * @param evalDataLoader hold-out для метрик eval; {@code null} — eval на train-потоке (прежнее поведение).
     */
    public LLMTrainer(GPTModel model, TrainingConfig config, DataLoader dataLoader, DataLoader evalDataLoader) {
        this(model, config, dataLoader, evalDataLoader, null, null);
    }

    /**
     * @param trainingEventCallback колбэк метрик (может быть {@code null} — эквивалентно {@link
     *     TrainingEventCallback#NOOP})
     * @param lossScalerOverride если не {@code null}, используется вместо {@link
     *     DynamicLossScaler#fromEnvironmentIfFp16()}
     */
    public LLMTrainer(
            GPTModel model,
            TrainingConfig config,
            DataLoader dataLoader,
            TrainingEventCallback trainingEventCallback,
            DynamicLossScaler lossScalerOverride) {
        this(model, config, dataLoader, null, trainingEventCallback, lossScalerOverride);
    }

    /**
     * Полный конструктор: опциональный {@code evalDataLoader} для hold-out validation.
     */
    public LLMTrainer(
            GPTModel model,
            TrainingConfig config,
            DataLoader dataLoader,
            DataLoader evalDataLoader,
            TrainingEventCallback trainingEventCallback,
            DynamicLossScaler lossScalerOverride) {
        TensorOpsGPU.requireCuda("LLMTrainer");
        this.exitedDueToSupervisorRequest = false;
        this.model = model;
        this.config = config;
        model.setDropout(config.residualDropout, config.attentionDropout, config.embeddingDropout);
        this.dataLoader = dataLoader;
        this.evalDataLoader = evalDataLoader;
        this.trainingEventCallback =
                trainingEventCallback != null ? trainingEventCallback : TrainingEventCallback.NOOP;
        this.supervisedStopRequested = false;
        this.optimizer = AdamOptimizer.fromConfig(config);
        this.globalStep = 0;
        this.bestLoss = Float.MAX_VALUE;
        this.parameters = new ArrayList<>(model.getParameters());
        int batchesPerEpoch = Math.max(1, dataLoader.numBatches());
        int acc = config.accumulationSteps;
        int optimizerStepsPerEpoch = (batchesPerEpoch + acc - 1) / acc;
        this.totalTrainingSteps = Math.max(1, config.epochs * optimizerStepsPerEpoch);
        this.trainingStatsWriter =
                LlmTrainerEnvUtils.readBooleanEnv("JGPT_STATS_JSON", true)
                        ? new TrainingStatsWriter(Path.of("state"))
                        : null;
        if (trainingStatsWriter != null) {
            trainingStatsWriter.setConfig(
                    config,
                    totalTrainingSteps,
                    LlmTrainerEnvUtils.envTrimOrDefault("JGPT_STATS_PRESET", "-"),
                    LlmTrainerEnvUtils.envTrimOrDefault("JGPT_STATS_PRESET_IDX", "-"));
            trainingStatsWriter.setEvalDataSource(evalDataLoader != null ? "validation" : "train");
        }
        float wr = config.warmupRatio;
        if (wr > 0f) {
            this.warmupSteps = Math.max(1, (int) (totalTrainingSteps * wr));
        } else {
            this.warmupSteps = 0;
        }
        this.fp16Matmul = TensorOpsGPU.useFp16Matmul();
        this.dynamicLossScaler =
                lossScalerOverride != null ? lossScalerOverride : DynamicLossScaler.fromEnvironmentIfFp16();
        this.fp16DynamicResetEachEpoch =
                LlmTrainerEnvUtils.readBooleanEnv("JGPT_FP16_DYNAMIC_RESET_EACH_EPOCH", false);
        boolean ceAsyncEnv = LlmTrainerEnvUtils.readBooleanEnv("JGPT_CE_ASYNC", false);
        this.ceAsyncDevice = ceAsyncEnv;
        if (!config.usesSampledTrainLoss() && config.deviceLogitsTrainStep) {
            log.info(
                    "{} CE: H2D целей без sync, сумма loss на GPU, один D2H на окно accumulation (перед clip)",
                    LogFmt.badge("LOSS"));
        }
        if (ceAsyncDevice) {
            log.info(
                    "JGPT_CE_ASYNC=1: горячий цикл full-vocab CE этот флаг не использует; "
                            + "он оставлен для тестового harness (старые два sync на microbatch).");
        }
        if (fp16Matmul && dynamicLossScaler != null) {
            log.info(
                    "Динамический FP16 loss scale: старт {}×, рост каждые {} успешных шагов (макс {}×)",
                    String.format(Locale.ROOT, "%.0f", dynamicLossScaler.getScale()),
                    dynamicLossScaler.getGrowthInterval(),
                    String.format(Locale.ROOT, "%.0f", dynamicLossScaler.getMaxScale()));
            if (dynamicLossScaler.getRecoveryAfterMinStreak() > 0) {
                log.info(
                        "JGPT_FP16_DYNAMIC_RECOVERY_AFTER_MIN_STREAK={}: после стольких overflow подряд на min — сброс к {}×",
                        dynamicLossScaler.getRecoveryAfterMinStreak(),
                        String.format(Locale.ROOT, "%.4g", dynamicLossScaler.getBaselineScale()));
            }
            if (fp16DynamicResetEachEpoch) {
                log.info(
                        "JGPT_FP16_DYNAMIC_RESET_EACH_EPOCH=1: в начале каждой эпохи loss scale сбрасывается к стартовому.");
            }
        }
        this.exitAfterOptimizerSteps = LlmTrainerEnvUtils.readPositiveEnvInt("JGPT_EXIT_AFTER_STEP", 0);
        this.cudaTrimEveryOptimizerSteps = LlmTrainerEnvUtils.readCudaTrimEveryOptimizerStepsFromEnv();
        this.vramCleanupEveryOptimizerSteps = LlmTrainerEnvUtils.readVramCleanupEveryStepsFromEnv();
        if (cudaTrimEveryOptimizerSteps > 0) {
            log.info(
                    "{} JGPT_CUDA_TRIM_EVERY_STEPS={} — периодический trim пулов CUDA после успешного шага",
                    LogFmt.badge("CFG"),
                    cudaTrimEveryOptimizerSteps);
        }
        if (vramCleanupEveryOptimizerSteps > 0) {
            log.info(
                    "{} JGPT_VRAM_CLEANUP_EVERY_STEPS={} — периодический purge кэшей/пулов после успешного шага",
                    LogFmt.badge("CFG"),
                    vramCleanupEveryOptimizerSteps);
        }
        if (cudaTrimEveryOptimizerSteps == 0 && vramCleanupEveryOptimizerSteps == 0) {
            log.info(
                    "{} периодический VRAM cleanup/trim выключены (канонический GPU-train)",
                    LogFmt.badge("CFG"));
        }
        this.lastGlobalGradNorm = 0f;
        this.checkpointAsyncIo =
                LlmTrainerEnvUtils.readBooleanEnv("JGPT_CHECKPOINT_ASYNC", false)
                        || Boolean.getBoolean("jgpt.checkpoint.async");
        this.checkpointIoExecutor =
                checkpointAsyncIo
                        ? Executors.newSingleThreadExecutor(
                                r -> {
                                    Thread t = new Thread(r, "jgpt-checkpoint-io");
                                    t.setDaemon(true);
                                    return t;
                                })
                        : null;
        if (config.useGpuResident) {
            if (!TensorOpsGPU.isGpuAvailable()) {
                throw new IllegalArgumentException(
                        "TrainingConfig.useGpuResident requires CUDA (GPU not available)");
            }
            if (!model.isGpuResident()) {
                throw new IllegalArgumentException(
                        "TrainingConfig.useGpuResident requires GPTModel constructed with gpuResident=true");
            }
            if (config.mergeFirstGpuResidentTrain) {
                if (!config.deviceLogitsTrainStep || !config.deviceDecoderBackward) {
                    throw new IllegalArgumentException(
                            "mergeFirstGpuResidentTrain requires deviceLogitsTrainStep and deviceDecoderBackward");
                }
            } else if (!config.fullGpuTrainStep || !config.deviceDecoderBackward) {
                throw new IllegalArgumentException(
                        "TrainingConfig.useGpuResident with CUDA requires fullGpuTrainStep and deviceDecoderBackward "
                                + "(unified VRAM training path); use LLMConfig.toTrainingConfig() or the full TrainingConfig constructor.");
            }
        }
        if (config.fullGpuTrainStep) {
            if (!config.useGpuResident) {
                throw new IllegalArgumentException("fullGpuTrainStep requires useGpuResident");
            }
            if (!model.canFullGpuTrain()) {
                throw new IllegalArgumentException(
                        "fullGpuTrainStep requires canFullGpuTrain (decoder pipeline)");
            }
        }
        if (config.mergeFirstGpuResidentTrain && !model.canFullGpuTrain()) {
            throw new IllegalArgumentException(
                    "mergeFirstGpuResidentTrain requires canFullGpuTrain (decoder pipeline)");
        }
        if (config.usesSampledTrainLoss()) {
            if (!config.fullGpuTrainStep || !config.deviceLogitsTrainStep || !config.deviceDecoderBackward) {
                throw new IllegalArgumentException(
                        "sampled train loss requires unified full GPU path "
                                + "(fullGpuTrainStep + deviceLogitsTrainStep + deviceDecoderBackward)");
            }
            if (config.sampledCeNegativeMode != SampledNegativeMode.BATCH_SHARED_UNIFORM) {
                throw new IllegalArgumentException(
                        "sampled train loss currently supports only BATCH_SHARED_UNIFORM negatives");
            }
            if (ceAsyncDevice) {
                throw new IllegalArgumentException(
                        "sampled train loss does not support JGPT_CE_ASYNC yet; disable async CE for sampled mode");
            }
            log.info(
                    "{} train-only sampled CE: candidates={} mode={} (eval остаётся full-vocab)",
                    LogFmt.badge("LOSS"),
                    config.sampledCeCandidates,
                    config.sampledCeNegativeMode);
            log.info(
                    "{} sampled PERF accounting: candidate-id prep + candidate LM-head входят в \"прямой\"; "
                            + "\"лосс+∂CE\" покрывает только sampled CE",
                    LogFmt.badge("PERF"));
        }
        if (config.deviceLogitsTrainStep) {
            model.setDeviceLogitsEnabled(true);
        }
        if (config.deviceDecoderBackward) {
            model.setDeviceDecoderBackward(true);
        }
    }

    /** Сигнал {@link #train()} завершить цикл и выйти (сохранение — на усмотрение вызывающего). */
    public void requestSupervisedStop() {
        this.supervisedStopRequested = true;
    }

    public boolean exitedDueToSupervisorRequest() {
        return exitedDueToSupervisorRequest;
    }

    /** Масштаб для CE и градиента по логитам (текущий шаг оптимизатора / накопление). */
    float lossScaleForForward() {
        if (!fp16Matmul) {
            return 1f;
        }
        return dynamicLossScaler.getScale();
    }

    /**
     * Эффективный LR: линейный warmup, затем косинусный спад к нулю к концу обучения.
     *
     * @param stepForLr номер шага 1…totalTrainingSteps (совпадает с {@code globalStep + 1} до инкремента).
     */
    float learningRateForStep(int stepForLr) {
        return LearningRateScheduler.learningRateAtStep(
                stepForLr,
                totalTrainingSteps,
                warmupSteps,
                config.learningRate,
                config.lrSchedule,
                config.minLrRatio);
    }

    /**
     * Сводка env и эффективных флагов для сверки с {@code scripts/linux/jgpt-smart.sh}; ключи зондов
     * (JGPT_BATCH_PROBE*, JGPT_PROBE_*) в {@link #train()} не читаются.
     */
    private void logTensorTrainingEnvSnapshot() {
        log.info(
                "Сводка JGPT_* (обучение): батч direct={}, pinned={}; prefetch={}; async чекпоинт={}; "
                        + "выход после шага={}; trainPerf={}; profile={}; timings={}; generateGpuKv={}",
                dataLoader.usesDirectBatchBuffers(),
                dataLoader.usesPinnedHostBatchBuffers(),
                LlmTrainerEnvUtils.batchPrefetchEnabled(),
                checkpointAsyncIo,
                exitAfterOptimizerSteps > 0 ? Integer.toString(exitAfterOptimizerSteps) : "0 (выкл.)",
                LlmTrainerEnvUtils.envRawOrDash("JGPT_TRAIN_PERF"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_PROFILE"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_TIMINGS"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_GENERATE_GPU_KV"));
        log.info(
                "  пресет/env: канонический GPU-train={} (pipeline={}) train loss={} sampled candidates={} "
                        + "sampled negatives={} размер батча (ovr)={} кэш FP16={} FP16 dyn старт={} "
                        + "FP16 dyn интервал={} FP16 dyn макс={} FP16 aux soften scale={} CUDA_LIB={}",
                LLMConfig.canonicalGpuTrain(),
                model.isDecoderGpuPipeline(),
                config.trainLossMode,
                config.usesSampledTrainLoss() ? Integer.toString(config.sampledCeCandidates) : "-",
                config.usesSampledTrainLoss() ? config.sampledCeNegativeMode : "-",
                LlmTrainerEnvUtils.envRawOrDash("JGPT_BATCH_SIZE"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_ACTIVATION_CACHE_FP16"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_FP16_DYNAMIC_INITIAL"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_FP16_DYNAMIC_GROWTH_INTERVAL"),
                LlmTrainerEnvUtils.envRawOrDash("JGPT_FP16_DYNAMIC_MAX"),
                LlmTrainerGpuUtils.fp16AuxSoftenScaleAfterInfer() ? "1" : "0",
                LlmTrainerEnvUtils.envCudaLibSummary());
        if (TensorOpsGPU.isGpuAvailable()) {
            log.info(
                    "  TensorOpsGPU (при загрузке класса): FP16_MATMUL={} CE_мин_элементов={} FlashAttention={}",
                    TensorOpsGPU.useFp16Matmul(),
                    TensorOpsGPU.ceGpuMinElements(),
                    TensorOpsGPU.FLASH_ATTENTION);
        }
        {
            String tensorJavaMem = System.getenv("JGPT_JAVA_MEM");
            log.info(
                    "  JVM: maxHeap≈{} МиБ; env JGPT_JAVA_MEM={}",
                    Runtime.getRuntime().maxMemory() / (1024L * 1024L),
                    tensorJavaMem == null || tensorJavaMem.isBlank()
                            ? "—"
                            : tensorJavaMem.strip());
        }
        String legacyDynFlag = System.getenv("JGPT_FP16_DYNAMIC_LOSS_SCALE");
        if (legacyDynFlag != null && !legacyDynFlag.isBlank()) {
            log.warn(
                    "JGPT_FP16_DYNAMIC_LOSS_SCALE={} в env не используется: при FP16 matmul всегда динамический loss scale (JGPT_FP16_DYNAMIC_INITIAL / _GROWTH_INTERVAL / _MAX)",
                    legacyDynFlag.strip());
        }
        log.info(
                "  в train() не используются: JGPT_BATCH_PROBE* / JGPT_PROBE_* (зонды в отдельных тестах)");
    }

    /**
     * Сводка для сопоставимости экспериментов: эффективный batch в токенах, шаги оптимизатора на эпоху, интервал eval
     * в «эпохах», источник eval (train / hold-out).
     */
    private void logExperimentScheduleSummary() {
        int batches = Math.max(1, dataLoader.numBatches());
        int acc = Math.max(1, config.accumulationSteps);
        int optPerEpoch = (batches + acc - 1) / acc;
        long tokensPerOpt = (long) config.batchSize * (long) acc * (long) config.maxSeqLen;
        double evalEveryEpochs =
                optPerEpoch > 0 ? (double) config.evalEverySteps / (double) optPerEpoch : 0d;
        log.info(
                "{} эффективный batch: {} токенов на шаг оптимизатора (batch×accum×seq)",
                LogFmt.badge("EXP"),
                tokensPerOpt);
        log.info(
                "{} ~{} шагов оптимизатора на эпоху; eval каждые {} шагов ≈ каждые {} эпох; базовый LR={}",
                LogFmt.badge("EXP"),
                optPerEpoch,
                config.evalEverySteps,
                String.format(Locale.ROOT, "%.3f", evalEveryEpochs),
                String.format(Locale.ROOT, "%.4g", config.learningRate));
        if (evalDataLoader != null) {
            log.info(
                    "{} eval: отдельная валидация — {} окон, до {} полных батчей за проход (train не пересекается)",
                    LogFmt.badge("EXP"),
                    evalDataLoader.numSequences(),
                    evalDataLoader.numBatches());
        } else {
            log.info(
                    "{} eval: по train-потоку (индекс батча сохраняется). Hold-out: задайте JGPT_VAL_FRACTION в AllBooksTrain",
                    LogFmt.badge("EXP"));
        }
    }

    public void train() throws IOException {
        exitedDueToSupervisorRequest = false;
        boolean stopBeforeLoop = supervisedStopRequested;
        supervisedStopRequested = false;
        TrainingStopFile.installOsInterrupt(this::requestSupervisedStop);
        if (stopBeforeLoop || TrainingStopFile.isPresent(TrainingStopFile.resolveFromEnv())) {
            requestSupervisedStop();
        }
        log.info("{} старт обучения", LogFmt.badge("TRAIN"));
        log.info("{} конфигурация: {}", LogFmt.badge("CFG"), config);
        log.info(
                "Расписание LR: {} (min_lr_ratio={}), разогрев: шаги {} из {} (доля warmup {})",
                config.lrSchedule,
                config.minLrRatio,
                warmupSteps,
                totalTrainingSteps,
                config.warmupRatio);
        log.info(
                "Накопление градиента: {} микробатч(а/ей) на шаг; CE = token-mean по валидным токенам окна",
                config.accumulationSteps);
        log.info(
                "Логирование: каждые {} шаг(ов); автогенерация текста: {}",
                config.logEverySteps,
                config.interactiveSampleEverySteps > 0
                        ? ("каждые " + config.interactiveSampleEverySteps + " шагов (русские промпты)")
                        : "выкл.");
        log.info(
                "Данные: {} последовательностей, {} батчей/эпоха, всего ~{} шагов оптимизатора",
                dataLoader.numSequences(),
                dataLoader.numBatches(),
                totalTrainingSteps);
        logExperimentScheduleSummary();
        if (config.useGpuResident) {
            log.info(
                    "Канонический GPU-train: веса, CE, decoder backward и Adam на VRAM; host — данные и чекпоинты.");
        }
        if (config.earlyStopEvalPatience > 0
                || config.earlyStopTrainDownEvalUp
                || (config.earlyStopMinGradNorm > 0f && config.earlyStopGradNormPatience > 0)) {
            log.info(
                    "Ранний останов: терпение_eval={}, train↓_eval↑={}, мин_норма_grad={}, терпение_grad={}",
                    config.earlyStopEvalPatience,
                    config.earlyStopTrainDownEvalUp,
                    config.earlyStopMinGradNorm > 0f
                            ? String.format(Locale.ROOT, "%.1e", config.earlyStopMinGradNorm)
                            : "выкл.",
                    config.earlyStopGradNormPatience);
        }

        int trainCeFloatElems =
                config.usesSampledTrainLoss()
                        ? config.batchSize
                                * config.maxSeqLen
                                * LlmTrainerCrossEntropy.effectiveSampledCandidateCount(this, config.vocabSize)
                        : config.batchSize * config.maxSeqLen * config.vocabSize;
        int evalFullLogitElems = config.batchSize * config.maxSeqLen * config.vocabSize;
        log.info("Ускорение (см. также логи TensorOpsGPU при старте JVM):");
        log.info(
                "  • FP16 GEMM (matmul / внимание / matmul+ReLU): {}",
                fp16Matmul ? "вкл." : "выкл.");
        if (dynamicLossScaler != null) {
            log.info(
                    "  • Динамический loss scale: текущий {}×, рост каждые {} успешных шагов (max {}×); снимается перед клипом",
                    String.format("%.0f", dynamicLossScaler.getScale()),
                    dynamicLossScaler.getGrowthInterval(),
                    String.format("%.0f", dynamicLossScaler.getMaxScale()));
            log.info(
                    "  • При overflow шаг пропускается, scale снижается; после стабильных шагов — осторожный рост (интервал {})",
                    dynamicLossScaler.getGrowthInterval());
        } else {
            log.info("  • Масштаб loss FP16: не используется (FP16 matmul выкл.)");
        }
        if (config.usesSampledTrainLoss()) {
            log.info(
                    "  • CE train (sampled) на GPU: {} — буфер кандидатных логитов ~{} float (batch×seq×candidates); "
                            + "eval по-прежнему full-vocab ~{} float; порог CE ≥ {} float (устар., перем. {})",
                    TensorOpsGPU.shouldUseGpuCrossEntropy(trainCeFloatElems) ? "вкл." : "выкл.",
                    trainCeFloatElems,
                    evalFullLogitElems,
                    TensorOpsGPU.ceGpuMinElements(),
                    "JGPT_CE_GPU_MIN_ELEMENTS");
        } else {
            log.info(
                    "  • CE и градиент по логитам на GPU: {} (логиты: {} float; порог CE ≥ {} float, перем. {})",
                    TensorOpsGPU.shouldUseGpuCrossEntropy(trainCeFloatElems) ? "вкл." : "выкл.",
                    trainCeFloatElems,
                    TensorOpsGPU.ceGpuMinElements(),
                    "JGPT_CE_GPU_MIN_ELEMENTS");
        }

        logTensorTrainingEnvSnapshot();

        Files.createDirectories(Path.of(config.checkpointDir));

        TrainingProfiler profiler = TrainingProfiler.fromEnv();
        TrainingTimings timings = TrainingTimings.fromEnv();
        if (TensorTrainingPerfEnv.enabled()) {
            log.info(
                    "JGPT_TRAIN_PERF=1: как JGPT_PROFILE=1 + JGPT_TIMINGS=1 — подробный PERF на первые {} шаг(ов) после старта/reset/eval; у train_loss — ток/с и фазы каждые {} шаг(ов). "
                            + "После forward выполняется cuda stream sync — «прямой» включает GPU-forward, «лосс+∂CE» в основном CE (артефакт только этого режима).",
                    profiler != null ? profiler.maxDetailSteps() : 0,
                    config.logEverySteps);
        } else {
            if (profiler != null) {
                profiler.printBanner();
            }
            if (timings != null) {
                log.info(
                        "JGPT_TIMINGS=1: в строке train_loss — кратко ток/с и Σ фаз; развёрнуто — на следующей строке (только там же, где train_loss, каждые {} шаг(ов) оптимизатора).",
                        config.logEverySteps);
            }
        }
        if (profiler != null) {
            profiler.armDetailWindow("start");
        }
        final boolean profile = profiler != null || timings != null;

        if (globalStep >= totalTrainingSteps) {
            StepBeyondPlanPolicy beyond = StepBeyondPlanPolicy.fromEnvironment();
            if (beyond == StepBeyondPlanPolicy.RESTART_SCHEDULE) {
                int prev = globalStep;
                log.warn(
                        "globalStep={} >= totalTrainingSteps={} — JGPT_IF_STEP_BEYOND_PLAN=restart_schedule: "
                                + "сброс счётчика шагов и LR-расписания; веса, Adam и лучший eval сохранены. "
                                + "Иначе: JGPT_EPOCHS (расширить план), JGPT_FINETUNE=1 или другой чекпоинт.",
                        prev,
                        totalTrainingSteps);
                restartOptimizerScheduleForNewPlan();
            } else if (beyond == StepBeyondPlanPolicy.FAIL) {
                throw new TrainingPlanExhaustedException(
                        String.format(
                                Locale.ROOT,
                                "globalStep=%d >= totalTrainingSteps=%d — JGPT_IF_STEP_BEYOND_PLAN=fail. "
                                        + "Увеличьте JGPT_EPOCHS, задайте restart_schedule/skip или смените чекпоинт.",
                                globalStep,
                                totalTrainingSteps));
            } else {
                log.info(
                        "План обучения уже выполнен: шаг {}/{} — дальнейшие шаги пропускаются. "
                                + "(JGPT_IF_STEP_BEYOND_PLAN=skip; для продолжения: restart_schedule)",
                        globalStep,
                        totalTrainingSteps);
                if (profiler != null) {
                    profiler.printSummary();
                }
                return;
            }
        }

        ExecutorService prefetchExecutor =
                LlmTrainerEnvUtils.batchPrefetchEnabled()
                        ? Executors.newSingleThreadExecutor(
                                r -> {
                                    Thread t = new Thread(r, "jgpt-batch-prefetch");
                                    t.setDaemon(true);
                                    return t;
                                })
                        : null;
        try {
        if (prefetchExecutor != null) {
            log.info(
                    "Фоновая подготовка следующего батча на CPU ({}=1; выключить: 0 или -Djgpt.batch.prefetch=false).",
                    "JGPT_BATCH_PREFETCH");
        }
        int evalsWithoutImprovement = 0;
        float lastEvalLossSnapshot = Float.NaN;
        float lastTrainAtEval = Float.NaN;
        int gradNormSmallStreak = 0;
        boolean trainingStoppedEarly = false;
        boolean forceScalerResetNextEpoch = false;

        int startEpoch = Math.max(0, Math.min(loadedResumeEpochIndex, config.epochs));
        int resumeSeqCopy = loadedResumeDataLoaderIndex;
        boolean replayCkpt = resumeReplayCheckpointShuffles;
        loadedResumeEpochIndex = 0;
        loadedResumeDataLoaderIndex = 0;
        resumeReplayCheckpointShuffles = false;

        if (startEpoch > 0 || resumeSeqCopy > 0) {
            log.info(
                    "{} продолжение: эпоха {}/{}, индекс последовательности в эпохе {} (повтор shuffle={})",
                    LogFmt.badge("CKPT"),
                    startEpoch + 1,
                    config.epochs,
                    resumeSeqCopy,
                    replayCkpt);
        }
        if (trainingStatsWriter != null) {
            trainingStatsWriter.syncProgressFromResume(globalStep, startEpoch + 1, config.epochs);
            trainingStatsWriter.syncBestLossFromResume(bestLoss);
        }

        outer:
        for (int epoch = startEpoch; epoch < config.epochs; epoch++) {
            pendingCheckpointEpochIndex = epoch;
            long epochStartNs = System.nanoTime();
            log.info(
                    "{} эпоха {}/{}: батчей в эпохе {}",
                    LogFmt.badge("EPOCH"),
                    epoch + 1,
                    config.epochs,
                    dataLoader.numBatches());
            if (replayCkpt && epoch == startEpoch) {
                /* Повтор shuffle имитирует прошлые эпохи для согласованности RNG/порядка; лог — один раз. */
                for (int k = 0; k < epoch + 1; k++) {
                    dataLoader.shuffle(k == epoch);
                }
                int clamped = clampResumeSequenceIndex(resumeSeqCopy);
                dataLoader.setCurrentIndex(clamped);
                if (resumeSeqCopy != clamped) {
                    log.warn(
                            "{} индекс последовательности из чекпоинта {} приведён к {} (границы эпохи/батча)",
                            LogFmt.badge("CKPT"),
                            resumeSeqCopy,
                            clamped);
                }
            } else {
                dataLoader.shuffle();
            }
            if (fp16Matmul
                    && dynamicLossScaler != null
                    && (fp16DynamicResetEachEpoch || forceScalerResetNextEpoch)) {
                dynamicLossScaler.resetToInitial();
                log.info(
                        "{} reset к {}× в начале эпохи ({})",
                        LogFmt.badge("FP16"),
                        String.format(Locale.ROOT, "%.4g", dynamicLossScaler.getScale()),
                        fp16DynamicResetEachEpoch
                                ? "JGPT_FP16_DYNAMIC_RESET_EACH_EPOCH"
                                : "auto-recovery после неуспешной эпохи");
                if (profiler != null) {
                    profiler.armDetailWindow("fp16-reset");
                }
                forceScalerResetNextEpoch = false;
            }

            float epochLoss = 0f;
            int epochOptimizerAttempts = 0;
            int epochSuccessfulOptimizerSteps = 0;
            int microInAccum = 0;
            float accumWeightedLoss = 0f;
            int accumValidTokens = 0;
            long accFwdNs = 0;
            long accLossCeNs = 0;
            long accBwdNs = 0;
            long accTokens = 0;

            CompletableFuture<DataLoader.Batch> prefetchFut = null;

            if (!dataLoader.hasMore()) {
                log.warn(
                        "Эпоха {}: нет полных батчей (данных меньше, чем размер_батча × длина_последовательности).",
                        epoch + 1);
            }
            while (dataLoader.hasMore()) {
                Path stopFile = TrainingStopFile.resolveFromEnv();
                if (!supervisedStopRequested && TrainingStopFile.isPresent(stopFile)) {
                    log.warn(
                            "{} найден {} — мягкая остановка после текущего шага, затем checkpoint_final",
                            LogFmt.badge("STOP"),
                            stopFile);
                    TrainingStopFile.consume(stopFile);
                    requestSupervisedStop();
                }
                if (supervisedStopRequested) {
                    log.warn(
                            "{} обучение прервано (STOP-файл, Ctrl+C или супервизор)",
                            LogFmt.badge("STOP"));
                    trainingStoppedEarly = true;
                    exitedDueToSupervisorRequest = true;
                    break outer;
                }
                DataLoader.Batch batch;
                if (prefetchExecutor != null && prefetchFut != null) {
                    batch = LlmTrainerBatchPrefetch.takeNextBatchPrefetched(dataLoader, prefetchFut);
                } else {
                    batch = dataLoader.nextBatch();
                }
                prefetchFut = LlmTrainerBatchPrefetch.scheduleBatchPrefetch(dataLoader, prefetchExecutor);

                boolean lastBatchOfEpoch = !dataLoader.hasMore();
                microInAccum++;
                accTokens += (long) batch.input.getShape()[0] * config.maxSeqLen;

                long t0 = profile ? System.nanoTime() : 0L;
                Tensor logits;
                if (LlmTrainerCrossEntropy.canDeviceSampledTrainForward(this)) {
                    int batchSz = batch.input.getShape()[0];
                    int seqLen = batch.input.getShape()[1];
                    int vocabSize = config.vocabSize;
                    int rows = batchSz * seqLen;
                    int candCount = LlmTrainerCrossEntropy.effectiveSampledCandidateCount(this, vocabSize);
                    LlmTrainerCrossEntropy.prepareSampledCandidateIds(this, batch.target, rows, vocabSize, candCount);
                    logits =
                            model.forwardTrainingDeviceSampled(
                                    batch.input, sampledCandidateIdsDevice, sampledCandidateLogitsDevice, candCount);
                } else {
                    logits = model.forward(batch.input, true, config.useGpuResident);
                }
                boolean pipeCe = LlmTrainerCrossEntropy.usesDeviceCeWindow(this);
                if (TensorTrainingPerfEnv.enabled() && TensorOpsGPU.isGpuAvailable() && !pipeCe) {
                    /* Честное разбиение PERF. На оконном CE этот sync разрезал бы очередь между forward и backward. */
                    TensorOpsGPU.synchronizeStream();
                }
                long t1 = profile ? System.nanoTime() : 0L;
                int microRows = batch.input.getShape()[0] * batch.input.getShape()[1];
                if (pipeCe) {
                    LlmTrainerCrossEntropy.enqueueDeviceCeWindow(
                            this, logits, batch.target, microInAccum == 1, microInAccum - 1);
                    long t3 = profile ? System.nanoTime() : 0L;
                    model.backward(
                            logits,
                            microInAccum == 1,
                            config.fullGpuTrainStep
                                    && model.isGpuResident()
                                    && gpuTrainableParamGradsKnownClean
                                    && microInAccum == 1);
                    long t4 = profile ? System.nanoTime() : 0L;
                    if (profile) {
                        accFwdNs += t1 - t0;
                        accLossCeNs += t3 - t1;
                        accBwdNs += t4 - t3;
                    }
                } else {
                    float loss = LlmTrainerCrossEntropy.applyTrainLossAndGrad(this, logits, batch.target);
                    long t3 = profile ? System.nanoTime() : 0L;
                    model.backward(
                            logits,
                            microInAccum == 1,
                            config.fullGpuTrainStep
                                    && model.isGpuResident()
                                    && gpuTrainableParamGradsKnownClean
                                    && microInAccum == 1);
                    long t4 = profile ? System.nanoTime() : 0L;
                    if (profile) {
                        accFwdNs += t1 - t0;
                        accLossCeNs += t3 - t1;
                        accBwdNs += t4 - t3;
                    }
                    int nValid = LlmTrainerCrossEntropy.validCountFromScratch(this, microRows);
                    accumValidTokens += nValid;
                    if (nValid > 0 && Float.isFinite(loss)) {
                        accumWeightedLoss += loss * (float) nValid;
                    }
                }

                boolean shouldStep =
                        microInAccum >= config.accumulationSteps || lastBatchOfEpoch;
                if (!shouldStep) {
                    continue;
                }
                if (pipeCe) {
                    float[] ceWin = TensorOpsGPU.ceLossWindowRead();
                    long valid = Math.round(ceWin[1]);
                    accumValidTokens = valid > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) valid;
                    accumWeightedLoss = ceWin[0];
                }

                int windowDenom = LlmTrainerCrossEntropy.accumWindowTokenDenom(config);
                if (accumValidTokens <= 0) {
                    LlmTrainerOptimizerStep.zeroGradients(this, logits);
                    LlmTrainerOptimizerStep.clearGpuParamGradsAfterOverflowSkip(this);
                    if (config.fullGpuTrainStep && model.isGpuResident()) {
                        LlmTrainerOptimizerStep.zeroGpuGradsMarkingParamGradsClean(
                                this, model.gpuTensorByTrainableParameter());
                    }
                    microInAccum = 0;
                    accumWeightedLoss = 0f;
                    accumValidTokens = 0;
                    accFwdNs = 0;
                    accLossCeNs = 0;
                    accBwdNs = 0;
                    accTokens = 0;
                    continue;
                }
                float tokenMeanScale = LlmTrainerCrossEntropy.tokenMeanRescale(windowDenom, accumValidTokens);
                if (tokenMeanScale != 1f) {
                    LlmTrainerOptimizerStep.scaleGradients(parameters, tokenMeanScale);
                    if (model.isGpuResident() && TensorOpsGPU.isGpuAvailable()) {
                        LlmTrainerOptimizerStep.scaleGpuGradients(
                                model.gpuTensorByTrainableParameter(), tokenMeanScale);
                    }
                }

                float avgMicroLoss = accumWeightedLoss / (float) accumValidTokens;
                long t5 = profile ? System.nanoTime() : 0L;
                boolean stepped =
                        config.fullGpuTrainStep
                                ? LlmTrainerOptimizerStep.clipAndOptimizerStepFullGpu(this, logits, avgMicroLoss)
                                : LlmTrainerOptimizerStep.clipAndOptimizerStep(this, logits, avgMicroLoss);
                long t6 = profile ? System.nanoTime() : 0L;

                epochOptimizerAttempts++;
                epochLoss += avgMicroLoss;

                microInAccum = 0;
                accumWeightedLoss = 0f;
                accumValidTokens = 0;

                if (!stepped) {
                    if (config.accumulationSteps > 1) {
                        LlmTrainerOptimizerStep.zeroGradients(this, logits);
                        LlmTrainerOptimizerStep.clearGpuParamGradsAfterOverflowSkip(this);
                        if (config.fullGpuTrainStep && model.isGpuResident()) {
                            LlmTrainerOptimizerStep.zeroGpuGradsMarkingParamGradsClean(this, model.gpuTensorByTrainableParameter());
                        }
                        LlmTrainerGpuUtils.synchronizeGpuAfterOverflowSkip();
                    }
                    accFwdNs = 0;
                    accLossCeNs = 0;
                    accBwdNs = 0;
                    accTokens = 0;
                    continue;
                }

                overflowLogPlannedStepKey = -1;
                overflowSkipRepeatCount = 0;

                if (config.earlyStopMinGradNorm > 0f && config.earlyStopGradNormPatience > 0) {
                    if (lastGlobalGradNorm < config.earlyStopMinGradNorm) {
                        gradNormSmallStreak++;
                        if (gradNormSmallStreak >= config.earlyStopGradNormPatience) {
                            log.warn(
                                    "Ранний останов: глобальная норма градиента {} ниже порога {} — {} шагов подряд",
                                    String.format(Locale.ROOT, "%.2e", lastGlobalGradNorm),
                                    String.format(Locale.ROOT, "%.2e", config.earlyStopMinGradNorm),
                                    config.earlyStopGradNormPatience);
                            trainingStoppedEarly = true;
                            break outer;
                        }
                    } else {
                        gradNormSmallStreak = 0;
                    }
                }

                long snapFwdNs = accFwdNs;
                long snapLossCeNs = accLossCeNs;
                long snapBwdNs = accBwdNs;
                long snapAccTokens = accTokens;
                long snapOptNs = t6 - t5;
                if (profiler != null) {
                    profiler.recordStep(
                            accFwdNs,
                            accLossCeNs,
                            accBwdNs,
                            t6 - t5,
                            accTokens,
                            globalStep + 1);
                }
                if (timings != null) {
                    timings.recordOptimizerStep(accFwdNs, accLossCeNs, accBwdNs, t6 - t5, accTokens);
                }
                accFwdNs = 0;
                accLossCeNs = 0;
                accBwdNs = 0;
                accTokens = 0;

                epochSuccessfulOptimizerSteps++;
                globalStep++;
                trainingEventCallback.onOptimizerStepCompleted(globalStep, epoch + 1);
                if (trainingStatsWriter != null) {
                    long totalNs = snapFwdNs + snapLossCeNs + snapBwdNs + snapOptNs;
                    int tps =
                            totalNs > 0L
                                    ? (int)
                                            Math.min(
                                                    (long) Integer.MAX_VALUE,
                                                    snapAccTokens * 1_000_000_000L / totalNs)
                                    : 0;
                    trainingStatsWriter.onStep(
                            globalStep,
                            epoch + 1,
                            config.epochs,
                            avgMicroLoss,
                            learningRateForStep(globalStep),
                            tps);
                }

                if (globalStep == 1 || globalStep % config.logEverySteps == 0) {
                    float lr = learningRateForStep(globalStep);
                    int ep = epoch + 1;
                    if (timings != null) {
                        TrainingTimings.WindowLog timing = timings.formatForLogAndReset();
                        log.info(
                                "{} эпоха {}/{}  шаг {}  {}={}  lr={}  (прогресс шагов {}/{}){}",
                                LogFmt.badge("STEP"),
                                ep,
                                config.epochs,
                                globalStep,
                                config.usesSampledTrainLoss() ? "sampled_train_loss" : "train_loss",
                                String.format("%.4f", avgMicroLoss),
                                String.format("%.2e", lr),
                                globalStep,
                                totalTrainingSteps,
                                timing.inline().isEmpty() ? "" : ("  " + timing.inline()));
                        if (!timing.detailMultiline().isEmpty()) {
                            log.info("{}", timing.detailMultiline());
                        }
                    } else {
                        log.info(
                                "{} эпоха {}/{}  шаг {}  {}={}  lr={}  (прогресс шагов {}/{})",
                                LogFmt.badge("STEP"),
                                ep,
                                config.epochs,
                                globalStep,
                                config.usesSampledTrainLoss() ? "sampled_train_loss" : "train_loss",
                                String.format("%.4f", avgMicroLoss),
                                String.format("%.2e", lr),
                                globalStep,
                                totalTrainingSteps);
                    }
                }

                if (globalStep % config.evalEverySteps == 0) {
                    float evalLoss = LlmTrainerEvalAndSample.evaluate(this);
                    /* До saveCheckpoint / следующего train-batch: сброс кэша/graph и стрим, иначе иногда нечисловые ∂ на
                     * первом шаге после eval (пересечение infer-цепочки с обучением на том же stream). */
                    synchronizeTrainingPipelineAfterGpuAuxiliaryInfer("eval");
                    if (profiler != null) {
                        profiler.armDetailWindow("eval");
                    }
                    if (Float.isFinite(evalLoss)) {
                        // Сопоставимость: при смене метода eval в пределах сессии прежний best_loss не сравним.
                        if (bestLossEvalSampling != null
                                && !bestLossEvalSampling.equals(lastEvalSampling)
                                && bestLoss < Float.MAX_VALUE) {
                            log.warn(
                                    "{} метод eval сменился ({} → {}) — прежний best_loss={} не сравним, сброс для переоценки",
                                    LogFmt.badge("EVAL"),
                                    bestLossEvalSampling,
                                    lastEvalSampling,
                                    String.format(Locale.ROOT, "%.4f", bestLoss));
                            bestLoss = Float.MAX_VALUE;
                        }
                        boolean improvedBest = evalLoss < bestLoss;
                        if (improvedBest) {
                            bestLoss = evalLoss;
                            bestLossEvalSampling = lastEvalSampling;
                            saveCheckpoint("best");
                            evalsWithoutImprovement = 0;
                        } else if (config.earlyStopEvalPatience > 0) {
                            evalsWithoutImprovement++;
                            if (evalsWithoutImprovement >= config.earlyStopEvalPatience) {
                                log.warn(
                                        "Ранний останов: оценочный loss не улучшал лучший {} раз подряд (перплексия не падает)",
                                        config.earlyStopEvalPatience);
                                trainingStoppedEarly = true;
                                break outer;
                            }
                        }
                        if (config.earlyStopTrainDownEvalUp
                                && !Float.isNaN(lastEvalLossSnapshot)
                                && evalLoss > lastEvalLossSnapshot
                                && avgMicroLoss < lastTrainAtEval) {
                            log.warn(
                                     "Ранний останов: train loss снизился относительно прошлого eval, eval loss вырос — признак переобучения");
                            trainingStoppedEarly = true;
                            break outer;
                        }
                        lastEvalLossSnapshot = evalLoss;
                        lastTrainAtEval = avgMicroLoss;
                        if (evalDataLoader != null) {
                            log.info(
                                    "{} эпоха {}/{}: val_loss={} (лучший по val={})",
                                    LogFmt.badge("EVAL"),
                                    epoch + 1,
                                    config.epochs,
                                    String.format(Locale.ROOT, "%.4f", evalLoss),
                                    LlmTrainerTrainingFormat.formatEvalBestLossForLog(bestLoss));
                        } else {
                            log.info(
                                    "{} эпоха {}/{}: eval_loss={} (лучший сохранённый={})",
                                    LogFmt.badge("EVAL"),
                                    epoch + 1,
                                    config.epochs,
                                    String.format(Locale.ROOT, "%.4f", evalLoss),
                                    LlmTrainerTrainingFormat.formatEvalBestLossForLog(bestLoss));
                        }
                        trainingEventCallback.onEvalCompleted(
                                epoch + 1, evalLoss, bestLoss, improvedBest);
                        if (trainingStatsWriter != null) {
                            trainingStatsWriter.setEvalSampling(lastEvalSampling, lastEvalBatches, lastEvalTokens);
                            trainingStatsWriter.onEval(
                                    globalStep,
                                    evalLoss,
                                    (float) Math.exp((double) evalLoss),
                                    bestLoss);
                        }
                    }
                    if (TensorOpsGPU.isGpuAvailable()) {
                        TensorOpsGPU.synchronizeStream();
                    }
                }

                if (cudaTrimEveryOptimizerSteps > 0
                        && globalStep % cudaTrimEveryOptimizerSteps == 0
                        && model.isGpuResident()
                        && TensorOpsGPU.isGpuAvailable()) {
                    TensorOpsGPU.synchronizeStream();
                    TensorOpsGPU.drainDeferredGpuBuffers();
                    TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
                }

                /* GC-phantom GPU buffers: не периодический trim, а возврат native ptr после финализации. */
                if (TensorOpsGPU.isGpuAvailable()) {
                    GpuFloatBuffer.drainLeaked();
                    GpuHalfBuffer.drainLeaked();
                    GpuIntBuffer.drainLeaked();
                    GpuTensor.drainLeaked();
                }

                /* Опциональный purge кэшей (выкл. по умолчанию). Барьеры после eval/sample — отдельно. */
                if (vramCleanupEveryOptimizerSteps > 0
                        && globalStep % vramCleanupEveryOptimizerSteps == 0
                        && model.isGpuResident()) {
                    if (log.isDebugEnabled()) {
                        log.debug("{} периодическая очистка VRAM на шаге {}", LogFmt.badge("VRAM"), globalStep);
                    }
                    log.info("{} перед purge ThreadLocal пула", LogFmt.badge("VRAM"));
                    BlockActivationCacheDevice.purgeThreadLocalPool();
                    model.prepareForTrainingAfterInteractiveGeneration();
                    GpuPendingGradients.cleanupThreadLocal();
                    GpuWorkspaceCleanup.releaseAllGpuWorkspacesThreadLocal();
                    TensorOpsGPU.synchronizeStream();
                    TensorOpsGPU.drainDeferredGpuBuffers();
                    TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
                }

                if (globalStep % config.saveEverySteps == 0) {
                    saveCheckpoint("step_" + globalStep);
                }

                LlmTrainerEvalAndSample.maybeAutoSample(this, epoch + 1);
                if (model.isGpuResident() && TensorOpsGPU.isGpuAvailable()) {
                    /* saveCheckpoint/syncWeights — async D2H на том же stream; барьер до следующего train-forward. */
                    TensorOpsGPU.synchronizeStream();
                }
                if (globalStep >= totalTrainingSteps) {
                    log.info(
                            "Достигнут лимит плана обучения: шаг {}/{} — завершение.",
                            globalStep,
                            totalTrainingSteps);
                    if (profiler != null) {
                        profiler.printSummary();
                    }
                    return;
                }
                if (exitAfterOptimizerSteps > 0 && globalStep >= exitAfterOptimizerSteps) {
                    log.info(
                            "Ранний выход: переменная JGPT_EXIT_AFTER_STEP={}",
                            exitAfterOptimizerSteps);
                    if (profiler != null) {
                        profiler.printSummary();
                    }
                    return;
                }
            }

            float avgLoss = epochLoss / Math.max(1, epochOptimizerAttempts);
            long epochElapsedNs = System.nanoTime() - epochStartNs;
            String durationStr = LlmTrainerTrainingFormat.formatEpochDuration(epochElapsedNs);
            String lossStr = String.format("%.4f", avgLoss);
            if (epochSuccessfulOptimizerSteps == 0 && epochOptimizerAttempts > 0) {
                log.warn(
                        "Эпоха {}: успешных шагов оптимизатора 0 из {}; средний train_loss — по forward (веса не обновлялись).",
                        epoch + 1,
                        epochOptimizerAttempts);
                if (fp16Matmul && dynamicLossScaler != null && !fp16DynamicResetEachEpoch) {
                    forceScalerResetNextEpoch = true;
                    log.warn(
                            "Эпоха {}: авто-восстановление FP16 scaler — в начале следующей эпохи будет reset к {}× "
                                    + "(включите {}=1, чтобы всегда сбрасывать между эпохами).",
                            epoch + 1,
                            String.format(Locale.ROOT, "%.4g", dynamicLossScaler.getBaselineScale()),
                            "JGPT_FP16_DYNAMIC_RESET_EACH_EPOCH");
                }
            }
            String epochTail =
                    epochSuccessfulOptimizerSteps < epochOptimizerAttempts
                            ? String.format(
                                    Locale.ROOT,
                                    "  (шаги оптимизатора: %d/%d)",
                                    epochSuccessfulOptimizerSteps,
                                    epochOptimizerAttempts)
                            : "";
            log.info(
                    "{} эпоха {} завершена: средний train_loss={}, длительность={}{}",
                    LogFmt.badge("EPOCH"),
                    epoch + 1,
                    lossStr,
                    LogFmt.success(durationStr),
                    epochTail);

            pendingCheckpointEpochIndex = epoch + 1;
            pendingCheckpointDataLoaderIndex = 0;
            saveCheckpoint("epoch_" + (epoch + 1));
            dataLoader.reset();
            /* После эпохи: trim пула и сброс кэшей. Граница фазы, не периодический leak-workaround. */
            if (model.isGpuResident() && TensorOpsGPU.isGpuAvailable()) {
                TensorOpsGPU.drainDeferredGpuBuffers();
                TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
            }

            /* Очистка ThreadLocal пула BlockActivationCacheDevice для предотвращения утечки VRAM.
             * Пул накапливает буферы при POOL=1, которые не освобождаются при смерти потоков. */
        log.info("{} перед purge ThreadLocal пула", LogFmt.badge("VRAM"));
            BlockActivationCacheDevice.purgeThreadLocalPool();
            if (log.isInfoEnabled()) {
                log.info("{} очистка VRAM после эпохи: пул BlockActivationCacheDevice очищен", LogFmt.badge("VRAM"));
            }

            /* Очистка активационных кэшей модели для предотвращения утечки VRAM при GROW_ONLY=1.
             * Буферы в blockCachesDevice[] растут до максимального размера и не освобождаются между эпохами. */
            if (model.isGpuResident()) {
                model.prepareForTrainingAfterInteractiveGeneration();
                TensorOpsGPU.synchronizeStream();
                TensorOpsGPU.drainDeferredGpuBuffers();
                TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
                if (log.isInfoEnabled()) {
                    log.info("{} очистка VRAM после эпохи: активационные кэши модели очищены", LogFmt.badge("VRAM"));
                }
            }

            /* Очистка ThreadLocal GpuPendingGradients для предотвращения утечки VRAM. */
            GpuPendingGradients.cleanupThreadLocal();
            GpuWorkspaceCleanup.releaseAllGpuWorkspacesThreadLocal();
        }
        if (trainingStoppedEarly) {
            log.info("{} обучение остановлено по раннему критерию", LogFmt.badge("STOP"));
        } else {
            log.info("{} обучение по плану завершено", LogFmt.badge("TRAIN"));
        }
        if (fp16Matmul) {
            Fp16Metrics.global().logStats(log);
        }
        if (bestLoss == Float.MAX_VALUE) {
            log.info(
                    "Лучший оценочный loss: нет данных (не было ни одной оценки: шагов меньше evalEverySteps или интервал слишком большой).");
        } else {
            log.info("Лучший оценочный loss (сохранённый): {}", LlmTrainerTrainingFormat.formatEvalBestLossForLog(bestLoss));
        }
        if (profiler != null) {
            profiler.printSummary();
        }
        } finally {
            if (prefetchExecutor != null) {
                prefetchExecutor.shutdown();
                try {
                    if (!prefetchExecutor.awaitTermination(5, TimeUnit.SECONDS)) {
                        prefetchExecutor.shutdownNow();
                    }
                } catch (InterruptedException _) {
                    prefetchExecutor.shutdownNow();
                    Thread.currentThread().interrupt();
                }
            }
            GpuWorkspaceCleanup.releaseAllGpuWorkspacesThreadLocal();
            GpuPendingGradients.cleanupThreadLocal();
            GpuWorkspaceCleanup.releaseAllGpuWorkspacesThreadLocal();
            if (TensorOpsGPU.isGpuAvailable()) {
                TensorOpsGPU.synchronizeStream();
                TensorOpsGPU.drainDeferredGpuBuffers();
                TensorOpsGPU.cudaTrimDeviceMemoryPoolsBestEffort();
                TensorOpsGPU.cleanupCudaThreadResources();
            }
        }
    }

    public void saveCheckpoint(String name) throws IOException {
        LlmTrainerCheckpointIo.saveCheckpoint(this, name);
    }

    public void saveModelWeights(String name) throws IOException {
        LlmTrainerCheckpointIo.saveModelWeights(this, name);
    }

    /** {@code globalStep} из заголовка чекпоинта без загрузки Adam; {@code -1} — не прочитан. */
    public static int peekCheckpointGlobalStep(java.nio.file.Path checkpoint) {
        return LlmTrainerCheckpointIo.peekGlobalStep(checkpoint);
    }

    public void awaitPendingCheckpointWrites() {
        LlmTrainerCheckpointIo.awaitPendingCheckpointWrites(this);
    }

    public void loadCheckpoint(String path) throws IOException, ClassNotFoundException {
        LlmTrainerCheckpointIo.loadCheckpoint(this, path);
    }

    public void loadModelWeights(String name) throws IOException, ClassNotFoundException {
        String modelPath = Path.of(config.checkpointDir).resolve("model_" + name + ".bin").toString();
        model.loadWeights(modelPath);
    }

    public int getGlobalStep() {
        return globalStep;
    }

    /**
     * См. {@link #shutdownProgressBaselineStep}: {@code getGlobalStep() > getShutdownProgressBaselineStep()} означает,
     * что после загрузки чекпоина и возможного сброса плана был хотя бы один новый шаг оптимизатора.
     */
    public int getShutdownProgressBaselineStep() {
        return shutdownProgressBaselineStep;
    }

    void syncShutdownProgressBaselineFromGlobalStep() {
        shutdownProgressBaselineStep = globalStep;
    }

    /**
     * Идентичность validation для сопоставимости best_loss: checksum токенизатора + размер val + seed/доля.
     * Размер/seed/доля сами по себе не идентифицируют данные (корпус/токенизатор могут измениться) — поэтому
     * включаем контрольную сумму токенизатора. Состав корпуса добавляет инструмент переоценки.
     */
    static String evalValIdentity(DataLoader evalLoader) {
        // win — число val-ОКОН (numSequences), не документов (документы упакованы в окна; val_docs отдельно).
        return "tok=" + tokenizerChecksum()
                + ";win=" + evalLoader.numSequences()
                + ";seed=" + effectiveValSeed()
                + ";frac=" + effectiveValFraction();
    }

    /** Эффективный seed разбиения (env JGPT_VAL_SEED, иначе дефолт 42 — как AllBooksTrain.readValSeed). */
    private static long effectiveValSeed() {
        String e = System.getenv("JGPT_VAL_SEED");
        if (e == null || e.isBlank()) {
            return 42L;
        }
        try {
            return Long.parseLong(e.trim());
        } catch (NumberFormatException _) {
            return 42L;
        }
    }

    private static String effectiveValFraction() {
        String e = System.getenv("JGPT_VAL_FRACTION");
        return e == null || e.isBlank() ? "0" : e.trim();
    }

    private static volatile String cachedTokenizerChecksum;

    private static String tokenizerChecksum() {
        String c = cachedTokenizerChecksum;
        if (c != null) {
            return c;
        }
        String p = System.getenv("JGPT_TOKENIZER_PATH");
        java.nio.file.Path f =
                p != null && !p.isBlank()
                        ? java.nio.file.Path.of(p)
                        : java.nio.file.Path.of("checkpoints", "tokenizer_global.bin");
        try {
            java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[1 << 16];
            try (java.io.InputStream in = java.nio.file.Files.newInputStream(f)) {
                int n;
                while ((n = in.read(buf)) > 0) {
                    md.update(buf, 0, n);
                }
            }
            c = java.util.HexFormat.of().formatHex(md.digest());
        } catch (Exception _) {
            c = "?";
        }
        cachedTokenizerChecksum = c;
        return c;
    }

    /**
     * Шаг 3: сопоставимость best_loss при resume. Если сохранённый best получен другим методом eval/val (или
     * неизвестен — legacy), переоцениваем веса ИСТОРИЧЕСКОГО best ({@code bestWeights}) текущим методом, а не
     * текущие загруженные веса (resume может быть из final/step). Так baseline сохраняет смысл best. Загруженные
     * веса восстанавливаются после оценки. Вызывать после loadCheckpoint, до train().
     */
    public void reevaluateBestBaselineIfStale(String savedEvalSampling, String savedValIdentity, Path bestWeights) {
        if (bestLoss >= Float.MAX_VALUE) {
            return;
        }
        DataLoader evalLoader = evalDataLoader != null ? evalDataLoader : dataLoader;
        String currentSampling = EvalSampling.resolve(evalLoader.numBatches()).label();
        String currentValIdentity = evalValIdentity(evalLoader);
        boolean stale =
                savedEvalSampling == null
                        || !savedEvalSampling.equals(currentSampling)
                        || !java.util.Objects.equals(savedValIdentity, currentValIdentity);
        if (!stale) {
            bestLossEvalSampling = currentSampling;
            return;
        }
        log.warn(
                "{} best_loss={} получен другим eval ({} / {}) — переоценка весов best текущим методом ({} / {})",
                LogFmt.badge("CKPT"),
                String.format(Locale.ROOT, "%.4f", bestLoss),
                savedEvalSampling,
                savedValIdentity,
                currentSampling,
                currentValIdentity);
        // Оцениваем веса исторического best, а не текущие загруженные (resume может быть из final/step).
        float[][] backup = null;
        boolean swapped = false;
        if (bestWeights != null && java.nio.file.Files.isRegularFile(bestWeights)) {
            backup = snapshotHostWeights();
            try {
                model.loadWeights(bestWeights.toString());
                swapped = true;
            } catch (IOException | ClassNotFoundException e) {
                log.warn(
                        "{} не удалось загрузить веса best {}: {} — оценка текущих весов",
                        LogFmt.badge("CKPT"),
                        bestWeights.getFileName(),
                        e.toString());
                restoreHostWeights(backup);
                backup = null;
            }
        }
        float baseline = LlmTrainerEvalAndSample.evaluate(this);
        synchronizeTrainingPipelineAfterGpuAuxiliaryInfer("resume-eval");
        if (swapped) {
            restoreHostWeights(backup);
            model.syncGpuResidentWeightsFromHost();
            TensorOpsGPU.synchronizeStream();
        }
        if (Float.isFinite(baseline)) {
            bestLoss = baseline;
            bestLossEvalSampling = lastEvalSampling;
            log.info(
                    "{} baseline best_loss переоценён (веса {}): {}",
                    LogFmt.badge("CKPT"),
                    swapped ? bestWeights.getFileName() : "текущие",
                    String.format(Locale.ROOT, "%.4f", baseline));
        }
    }

    private float[][] snapshotHostWeights() {
        List<Tensor> ps = model.getParameters();
        float[][] out = new float[ps.size()][];
        for (int i = 0; i < ps.size(); i++) {
            out[i] = ps.get(i).internalBuffer().clone();
        }
        return out;
    }

    private void restoreHostWeights(float[][] backup) {
        List<Tensor> ps = model.getParameters();
        for (int i = 0; i < ps.size(); i++) {
            System.arraycopy(backup[i], 0, ps.get(i).internalBuffer(), 0, backup[i].length);
        }
    }

    /**
     * Шаг 3: переоценка реальных чекпоинтов на одном validation методами legacy64/sample/full. Данные готовятся
     * вызывающим один раз; здесь последовательно загружаются веса каждого чекпоинта и оцениваются. Результаты
     * (loss, токены, батчи, время) пишутся в {@code checkpointsDir/reeval_results.json} отдельно от training state.
     */
    public java.util.List<java.util.Map<String, Object>> reevalCheckpoints(Path checkpointsDir, String[] names)
            throws Exception {
        String modesEnv = System.getenv("JGPT_REEVAL_MODES");
        String[] modes =
                modesEnv != null && !modesEnv.isBlank()
                        ? modesEnv.split(",")
                        : new String[] {"legacy64", "sample", "full"};
        java.util.List<java.util.Map<String, Object>> results = new java.util.ArrayList<>();
        DataLoader evalLoader = evalDataLoader != null ? evalDataLoader : dataLoader;
        String valIdentity = evalValIdentity(evalLoader);
        Path out = checkpointsDir.resolve("reeval_results.jsonl");
        System.setProperty("jgpt.eval.progress", "1");
        log.info(
                "[REEVAL] старт: чекпоинты={} режимы={} valIdentity={}",
                java.util.Arrays.toString(names),
                java.util.Arrays.toString(modes),
                valIdentity);
        try (java.io.BufferedWriter w =
                java.nio.file.Files.newBufferedWriter(
                        out,
                        java.nio.charset.StandardCharsets.UTF_8,
                        java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.TRUNCATE_EXISTING)) {
            w.write("{\"valIdentity\":\"" + valIdentity.replace("\"", "'") + "\"}");
            w.newLine();
            w.flush();
            for (String name : names) {
                Path weights = checkpointsDir.resolve("model_" + name + ".bin");
                if (!java.nio.file.Files.isRegularFile(weights)) {
                    log.warn("[REEVAL] пропуск {}: нет {}", name, weights.getFileName());
                    continue;
                }
                model.loadWeights(weights.toString());
                TensorOpsGPU.synchronizeStream();
                log.info("[REEVAL] загружены веса {}", name);
                for (String mode : modes) {
                    System.setProperty("jgpt.eval.mode", mode);
                    long t0 = System.nanoTime();
                    float loss = LlmTrainerEvalAndSample.evaluate(this);
                    TensorOpsGPU.synchronizeStream();
                    long ms = (System.nanoTime() - t0) / 1_000_000;
                    java.util.Map<String, Object> row = new java.util.LinkedHashMap<>();
                    row.put("checkpoint", name);
                    row.put("mode", mode);
                    row.put("loss", loss);
                    row.put("tokens", lastEvalTokens);
                    row.put("batches", lastEvalBatches);
                    row.put("sampling", lastEvalSampling);
                    row.put("timeMs", ms);
                    results.add(row);
                    // Инкрементально: строка на диске сразу после замера — прерывание не уничтожает выполненное.
                    w.write(rowJson(row));
                    w.newLine();
                    w.flush();
                    log.info(
                            "[REEVAL] {} {}: loss={} токенов={} батчей={} время={} мс (сохранено)",
                            name,
                            mode,
                            String.format(Locale.ROOT, "%.4f", loss),
                            lastEvalTokens,
                            lastEvalBatches,
                            ms);
                    synchronizeTrainingPipelineAfterGpuAuxiliaryInfer("reeval");
                }
            }
        } finally {
            System.clearProperty("jgpt.eval.mode");
            System.clearProperty("jgpt.eval.progress");
        }
        log.info("[REEVAL] готово: {} строк в {}", results.size(), out);
        return results;
    }

    private static String rowJson(java.util.Map<String, Object> r) {
        return "{\"checkpoint\":\"" + r.get("checkpoint")
                + "\",\"mode\":\"" + r.get("mode")
                + "\",\"loss\":" + String.format(Locale.ROOT, "%.6f", (Float) r.get("loss"))
                + ",\"tokens\":" + r.get("tokens")
                + ",\"batches\":" + r.get("batches")
                + ",\"sampling\":\"" + r.get("sampling")
                + "\",\"timeMs\":" + r.get("timeMs") + "}";
    }

    /** Плановое число шагов оптимизатора за весь прогон ({@code epochs × stepsPerEpoch}). */
    public int getTotalTrainingSteps() {
        return totalTrainingSteps;
    }

    public float getBestLoss() {
        return bestLoss;
    }

    /**
     * Сброс позиции в плане после смены длины эпохи/батча: шаг 0 и начало эпохи, без сброса {@link #bestLoss}
     * и без очистки весов/Adam (в отличие от {@link #resetGlobalStep()}).
     */
    public void restartOptimizerScheduleForNewPlan() {
        globalStep = 0;
        optimizer.setStep(0);
        loadedResumeEpochIndex = 0;
        loadedResumeDataLoaderIndex = 0;
        pendingCheckpointEpochIndex = 0;
        pendingCheckpointDataLoaderIndex = 0;
        resumeReplayCheckpointShuffles = false;
        syncShutdownProgressBaselineFromGlobalStep();
    }

    /**
     * Сбрасывает {@code globalStep} в 0, обновляет шаг оптимайзера и сбрасывает лучший eval loss.
     * Используется при дообучении ({@code JGPT_FINETUNE=1}): веса и Adam-буферы
     * сохраняются, но косинусный LR-расписание и счётчик раннего останова перезапускаются.
     */
    public void resetGlobalStep() {
        globalStep = 0;
        optimizer.setStep(0);
        bestLoss = Float.MAX_VALUE;
        loadedResumeEpochIndex = 0;
        loadedResumeDataLoaderIndex = 0;
        pendingCheckpointEpochIndex = 0;
        pendingCheckpointDataLoaderIndex = 0;
        resumeReplayCheckpointShuffles = false;
        syncShutdownProgressBaselineFromGlobalStep();
    }

    /**
     * Приводит сырой индекс из чекпоинта к допустимому старту полного батча (кратно {@code batchSize}, не больше
     * последнего старта с {@link DataLoader#hasMore()}).
     */
    private int clampResumeSequenceIndex(int raw) {
        int n = dataLoader.numSequences();
        if (n <= 0) {
            return 0;
        }
        int bs = config.batchSize;
        int maxStart = n >= bs ? n - bs : 0;
        int idx = raw;
        if (idx < 0) {
            idx = 0;
        }
        if (idx > n) {
            idx = n;
        }
        if (bs > 1) {
            idx = (idx / bs) * bs;
        }
        return Math.min(idx, maxStart);
    }

    // ========== Test harness / full-GPU training API ==========

    /** Result of a single micro-batch forward + CE + backward. */
    public static final class TestMicrobatchResult {
        public final Tensor logits;
        public final float ceLoss;

        public TestMicrobatchResult(Tensor logits, float ceLoss) {
            this.logits = logits;
            this.ceLoss = ceLoss;
        }
    }

    /**
     * One micro-batch: forward → CE → backward. Used by tests to exercise the full pipeline.
     *
     * @param batch input + target
     * @param zeroGrads zero parameter gradients before backward
     * @return logits and CE loss
     */
    public TestMicrobatchResult testHarnessForwardCeBackward(DataLoader.Batch batch, boolean zeroGrads) {
        Tensor logits;
        if (LlmTrainerCrossEntropy.canDeviceSampledTrainForward(this)) {
            int batchSz = batch.input.getShape()[0];
            int seqLen = batch.input.getShape()[1];
            int vocabSize = config.vocabSize;
            int rows = batchSz * seqLen;
            int candCount = LlmTrainerCrossEntropy.effectiveSampledCandidateCount(this, vocabSize);
            LlmTrainerCrossEntropy.prepareSampledCandidateIds(this, batch.target, rows, vocabSize, candCount);
            logits =
                    model.forwardTrainingDeviceSampled(
                            batch.input, sampledCandidateIdsDevice, sampledCandidateLogitsDevice, candCount);
        } else {
            logits = model.forward(batch.input, true, config.useGpuResident);
        }
        float loss;
        if (ceAsyncDevice && !config.usesSampledTrainLoss() && config.deviceLogitsTrainStep && model.hasDeviceLogitsBuffers()) {
            LlmTrainerCrossEntropy.applyCrossEntropyLossAndGradDeviceAsync(this, logits, batch.target);
            TensorOpsGPU.synchronizeStream();
            model.backward(logits, zeroGrads);
            TensorOpsGPU.synchronizeStream();
            loss = TensorOpsGPU.crossEntropySoftmaxGradLossGpuDeviceReadPendingFromHost();
        } else {
            loss = LlmTrainerCrossEntropy.applyTrainLossAndGrad(this, logits, batch.target);
            model.backward(logits, zeroGrads);
        }
        if (TensorOpsGPU.isGpuAvailable()) {
            TensorOpsGPU.synchronizeStream();
        }
        return new TestMicrobatchResult(logits, loss);
    }

    /**
     * Clip + optimizer step. Routes to full-GPU path when {@code config.fullGpuTrainStep}.
     * Does not apply {@link LlmTrainerCrossEntropy#tokenMeanRescale}; tests that simulate an incomplete
     * window still pass {@code accumulationSteps / actualMicros} (same factor as the production rescale
     * when every token is valid).
     *
     * @param logits last micro-batch logits (for overflow check on host path)
     * @param loss token-mean CE across the accumulation window
     * @param partialScale correction factor for incomplete accumulation group ({@code accumulationSteps / actual})
     * @return true if weights updated
     */
    public boolean testHarnessClipAndOptimizerStep(Tensor logits, float loss, float partialScale) {
        boolean stepped;
        if (config.fullGpuTrainStep) {
            if (partialScale != 1f) {
                LlmTrainerOptimizerStep.scaleGradients(parameters, partialScale);
                LlmTrainerOptimizerStep.scaleGpuGradients(model.gpuTensorByTrainableParameter(), partialScale);
            }
            stepped = LlmTrainerOptimizerStep.clipAndOptimizerStepFullGpu(this, logits, loss);
        } else {
            if (partialScale != 1f) {
                LlmTrainerOptimizerStep.scaleGradients(parameters, partialScale);
            }
            stepped = LlmTrainerOptimizerStep.clipAndOptimizerStep(this, logits, loss);
        }
        if (stepped) {
            overflowLogPlannedStepKey = -1;
            overflowSkipRepeatCount = 0;
        }
        return stepped;
    }

}
