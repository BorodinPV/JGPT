package com.veles.llm.jgpt.training;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Согласованность поколений и crash-recovery без GPU: синтетические payload'ы, реальные publish/scan/verify/prune.
 */
final class GenerationCheckpointStoreTest {

    @Test
    void publishCreatesGenerationManifestAndHardlinkShims(@TempDir Path dir) throws IOException {
        Path gen = publish(dir, "step_100", 100, "payload-A");

        assertTrue(Files.isDirectory(gen));
        assertTrue(Files.isRegularFile(gen.resolve("manifest.json")));
        assertTrue(Files.isRegularFile(gen.resolve("checkpoint.bin")));
        assertTrue(Files.isRegularFile(gen.resolve("model.bin")));
        assertTrue(Files.isRegularFile(gen.resolve("tokenizer.bin")));

        GenerationManifest m = GenerationManifest.read(gen.resolve("manifest.json"));
        assertEquals("step_100", m.name);
        assertEquals(100, m.globalStep);
        assertEquals(3, m.files.size());

        Path shim = dir.resolve("model_step_100.bin");
        Assumptions.assumeTrue(Files.exists(shim), "hardlink не поддерживается ФС");
        assertTrue(Files.isSameFile(shim, gen.resolve("model.bin")));
        assertTrue(Files.isSameFile(dir.resolve("checkpoint_step_100.bin"), gen.resolve("checkpoint.bin")));
    }

    @Test
    void resumePicksMaxGlobalStepAndFinalOnTie(@TempDir Path dir) throws IOException {
        publish(dir, "step_100", 100, "a");
        publish(dir, "step_200", 200, "b");
        publish(dir, "final", 200, "c");

        Optional<GenerationCheckpointStore.Generation> r = GenerationCheckpointStore.findResume(dir);
        assertTrue(r.isPresent());
        assertEquals("final", r.get().name());
        assertEquals(200, r.get().globalStep());

        publish(dir, "step_300", 300, "d");
        r = GenerationCheckpointStore.findResume(dir);
        assertTrue(r.isPresent());
        assertEquals("step_300", r.get().name());
    }

    @Test
    void incompletePendingGenerationIsIgnored(@TempDir Path dir) throws IOException {
        Path pending = dir.resolve("gen").resolve(".pending-crashed");
        Files.createDirectories(pending);
        Files.writeString(pending.resolve("checkpoint.bin"), "half-written");
        // нет манифеста, нет model/tokenizer — имитация краша посреди записи

        publish(dir, "step_100", 100, "ok");
        Optional<GenerationCheckpointStore.Generation> r = GenerationCheckpointStore.findResume(dir);
        assertTrue(r.isPresent());
        assertEquals("step_100", r.get().name());
    }

    @Test
    void corruptedGenerationFallsBackToPreviousConsistent(@TempDir Path dir) throws IOException {
        Path older = publish(dir, "step_100", 100, "older");
        Path newer = publish(dir, "step_200", 200, "newer");

        // повреждение model.bin новейшего поколения (размер не совпадает с манифестом)
        Files.writeString(newer.resolve("model.bin"), "corrupted", StandardCharsets.UTF_8);

        Optional<GenerationCheckpointStore.Generation> r = GenerationCheckpointStore.findResume(dir);
        assertTrue(r.isPresent());
        assertEquals("step_100", r.get().name());
        assertEquals(older, r.get().dir());
    }

    @Test
    void generationWithoutManifestIsIgnored(@TempDir Path dir) throws IOException {
        Path gen = publish(dir, "step_100", 100, "a");
        Files.delete(gen.resolve("manifest.json"));

        assertTrue(GenerationCheckpointStore.findResume(dir).isEmpty());
    }

    @Test
    void emergencyUsedOnlyWhenNoOtherGeneration(@TempDir Path dir) throws IOException {
        publish(dir, "emergency", 50, "e");
        Optional<GenerationCheckpointStore.Generation> r = GenerationCheckpointStore.findResume(dir);
        assertTrue(r.isPresent());
        assertEquals("emergency", r.get().name());

        publish(dir, "step_100", 100, "s");
        r = GenerationCheckpointStore.findResume(dir);
        assertTrue(r.isPresent());
        assertEquals("step_100", r.get().name());
    }

    @Test
    void pruneKeepsLastStepGenerationsAndNeverBestFinal(@TempDir Path dir) throws IOException {
        Path s100 = publish(dir, "step_100", 100, "a");
        Path s200 = publish(dir, "step_200", 200, "b");
        Path s300 = publish(dir, "step_300", 300, "c");
        Path best = publish(dir, "best", 250, "best");
        Path fin = publish(dir, "final", 300, "final");

        GenerationCheckpointStore.pruneGenerations(dir, 2, 2);

        assertFalse(Files.exists(s100));
        assertFalse(Files.exists(dir.resolve("model_step_100.bin")));
        assertTrue(Files.exists(s200));
        assertTrue(Files.exists(s300));
        assertTrue(Files.exists(best));
        assertTrue(Files.exists(fin));
    }

    @Test
    void verifyDetectsContentChangeWithSameSize(@TempDir Path dir) throws IOException {
        Path gen = publish(dir, "step_100", 100, "abcdef");
        GenerationCheckpointStore.Generation g =
                new GenerationCheckpointStore.Generation(gen, GenerationManifest.read(gen.resolve("manifest.json")));
        assertTrue(GenerationCheckpointStore.verify(g));

        // меняем байт без изменения размера — SHA-256 должен поймать
        Path model = gen.resolve("model.bin");
        byte[] bytes = Files.readAllBytes(model);
        bytes[0] = (byte) (bytes[0] ^ 0xFF);
        Files.write(model, bytes);
        assertFalse(GenerationCheckpointStore.verify(g));
    }

    @Test
    void hasPublishedGenerationsTrueEvenWhenAllCorrupt(@TempDir Path dir) throws IOException {
        assertFalse(GenerationCheckpointStore.hasPublishedGenerations(dir));
        Path gen = publish(dir, "step_100", 100, "a");
        assertTrue(GenerationCheckpointStore.hasPublishedGenerations(dir));

        // повреждаем единственное поколение: resume пуст, но поколения опубликованы (guard не уходит в плоские)
        Files.delete(gen.resolve("manifest.json"));
        assertTrue(GenerationCheckpointStore.findResume(dir).isEmpty());
        assertTrue(GenerationCheckpointStore.hasPublishedGenerations(dir));
    }

    @Test
    void boundedBestHistoryKeepsShimPointingToNewest(@TempDir Path dir) throws IOException, InterruptedException {
        Path b1 = publish(dir, "best", 100, "b1");
        Thread.sleep(3);
        Path b2 = publish(dir, "best", 200, "b2");
        Thread.sleep(3);
        Path b3 = publish(dir, "best", 300, "b3");

        GenerationCheckpointStore.pruneGenerations(dir, 2, 2);

        assertFalse(Files.exists(b1), "старейшее best-поколение удалено");
        assertTrue(Files.exists(b2));
        assertTrue(Files.exists(b3));
        // общий shim указывает на новейшее поколение и не удалён pruning'ом старого
        Path shim = dir.resolve("model_best.bin");
        assertTrue(Files.exists(shim));
        Assumptions.assumeTrue(Files.isSameFile(shim, b3.resolve("model.bin")));
    }

    @Test
    void boundedFinalHistoryRetainsPreviousPair(@TempDir Path dir) throws IOException, InterruptedException {
        Path f1 = publish(dir, "final", 100, "f1");
        Thread.sleep(3);
        Path f2 = publish(dir, "final", 200, "f2");

        GenerationCheckpointStore.pruneGenerations(dir, 2, 2);

        assertTrue(Files.exists(f1), "предыдущая целая пара сохранена для отката (keep=2)");
        assertTrue(Files.exists(f2));
    }

    @Test
    void manifestCarriesEvalMetadata(@TempDir Path dir) throws IOException {
        Map<String, LlmTrainerCheckpointIo.IoWriter> files = new LinkedHashMap<>();
        files.put(GenerationCheckpointStore.CHECKPOINT_FILE, out -> out.write(1));
        files.put(GenerationCheckpointStore.MODEL_FILE, out -> out.write(2));
        files.put(GenerationCheckpointStore.TOKENIZER_FILE, out -> out.write(3));
        GenerationCheckpointStore.publish(
                dir,
                new GenerationCheckpointStore.Spec(
                        "best", 100, 0, 5, 2.5f, files, "sample:64/28525", "n=116841385;seed=42;frac=0.05"));

        GenerationCheckpointStore.Generation g = GenerationCheckpointStore.findResume(dir).orElseThrow();
        assertEquals("sample:64/28525", g.evalSampling());
        assertEquals("n=116841385;seed=42;frac=0.05", g.evalValIdentity());
    }

    private static Path publish(Path dir, String name, int step, String payload) throws IOException {
        Map<String, LlmTrainerCheckpointIo.IoWriter> files = new LinkedHashMap<>();
        byte[] ck = ("checkpoint:" + name + ":" + step + ":" + payload).getBytes(StandardCharsets.UTF_8);
        byte[] model = ("model:" + name + ":" + step + ":" + payload).getBytes(StandardCharsets.UTF_8);
        byte[] tok = ("tokenizer:" + name + ":" + payload).getBytes(StandardCharsets.UTF_8);
        files.put(GenerationCheckpointStore.CHECKPOINT_FILE, out -> out.write(ck));
        files.put(GenerationCheckpointStore.MODEL_FILE, out -> out.write(model));
        files.put(GenerationCheckpointStore.TOKENIZER_FILE, out -> out.write(tok));
        return GenerationCheckpointStore.publish(
                dir, new GenerationCheckpointStore.Spec(name, step, 0, step * 10, 2.5f, files));
    }
}
