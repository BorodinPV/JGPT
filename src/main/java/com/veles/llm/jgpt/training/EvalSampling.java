package com.veles.llm.jgpt.training;

import java.util.Locale;

/**
 * Шаг 3: воспроизводимая выборка батчей для eval по ВСЕМУ validation вместо фиксированного префикса.
 *
 * <ul>
 *   <li>{@code legacy64} — первые 64 батча (прежнее поведение, только для сравнения);</li>
 *   <li>{@code sample} (default) — N равномерно распределённых батчей по всему val: индекс
 *       {@code j*numBatches/N}, детерминированно, без шаффла; охватывает разные документы;</li>
 *   <li>{@code full} — все батчи val.</li>
 * </ul>
 *
 * <p>Конфигурация: {@code JGPT_EVAL_MODE} (sample|full|legacy64), {@code JGPT_EVAL_BATCHES} (N, default 64).
 * Способ выборки и её размер записываются в метаданные ({@link #label()}) — после смены метода прежний
 * {@code best_loss} напрямую не сравним с новым и требует переоценки.
 */
final class EvalSampling {

    enum Mode {
        LEGACY64,
        SAMPLE,
        FULL
    }

    final Mode mode;
    final int[] batchIndices;
    final int numBatchesTotal;
    final int requestedBatches;

    private EvalSampling(Mode mode, int[] batchIndices, int numBatchesTotal, int requestedBatches) {
        this.mode = mode;
        this.batchIndices = batchIndices;
        this.numBatchesTotal = numBatchesTotal;
        this.requestedBatches = requestedBatches;
    }

    static EvalSampling resolve(int numBatches) {
        Mode mode = parseMode(envOrProp("JGPT_EVAL_MODE", "jgpt.eval.mode"));
        int n = readPositiveInt("JGPT_EVAL_BATCHES", "jgpt.eval.batches", 64);
        return of(mode, n, numBatches);
    }

    private static String envOrProp(String envKey, String propKey) {
        String e = System.getenv(envKey);
        if (e != null && !e.isBlank()) {
            return e;
        }
        return System.getProperty(propKey);
    }

    static EvalSampling of(Mode mode, int requestedBatches, int numBatches) {
        int total = Math.max(0, numBatches);
        int[] idx;
        switch (mode) {
            case LEGACY64 -> idx = range(Math.min(64, total));
            case FULL -> idx = range(total);
            case SAMPLE -> {
                int count = Math.min(Math.max(1, requestedBatches), total);
                idx = evenlySpaced(count, total);
            }
            default -> idx = range(0);
        }
        return new EvalSampling(mode, idx, total, requestedBatches);
    }

    /** Равномерно по всему диапазону: {@code floor(j*total/count)}, j=0..count-1. Детерминированно. */
    static int[] evenlySpaced(int count, int total) {
        if (count <= 0 || total <= 0) {
            return new int[0];
        }
        int[] a = new int[count];
        for (int j = 0; j < count; j++) {
            a[j] = (int) ((long) j * total / count);
        }
        return a;
    }

    private static int[] range(int n) {
        int[] a = new int[Math.max(0, n)];
        for (int i = 0; i < a.length; i++) {
            a[i] = i;
        }
        return a;
    }

    /** Метаданное для сопоставимости: метод, фактическое число батчей, всего батчей val. */
    String label() {
        return String.format(Locale.ROOT, "%s:%d/%d", mode.name().toLowerCase(Locale.ROOT), batchIndices.length, numBatchesTotal);
    }

    private static Mode parseMode(String raw) {
        if (raw == null || raw.isBlank()) {
            return Mode.SAMPLE;
        }
        return switch (raw.trim().toLowerCase(Locale.ROOT)) {
            case "full" -> Mode.FULL;
            case "legacy64", "legacy", "first64" -> Mode.LEGACY64;
            default -> Mode.SAMPLE;
        };
    }

    private static int readPositiveInt(String envKey, String propKey, int def) {
        String e = envOrProp(envKey, propKey);
        if (e == null || e.isBlank()) {
            return def;
        }
        try {
            int v = Integer.parseInt(e.trim());
            return v > 0 ? v : def;
        } catch (NumberFormatException _) {
            return def;
        }
    }
}
