package com.veles.llm.jgpt.app;

import com.veles.llm.jgpt.data.*;
import java.nio.file.*;
import java.util.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class PackedTokenCacheTest {
    @TempDir Path temporary;

    @Test
    void diskWindowsShuffleAndResumeMatchOriginalPacking() throws Exception {
        Path corpus = Files.createDirectory(temporary.resolve("corpus"));
        List<String> texts = new ArrayList<>();
        List<Path> files = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            String text = ("Статья номер " + i + ". Русский текст, числа 12345, <user>пример<assistant>ответ. ").repeat(i + 2);
            Path file = corpus.resolve(String.format("%03d.txt", i));
            Files.writeString(file, text);
            texts.add(text);
            files.add(file);
        }
        Path empty = corpus.resolve("empty.txt");
        Files.writeString(empty, "");
        files.add(empty);
        BPETokenizer tokenizer = BPETokenizer.train(texts, 256, false);
        Path tok = temporary.resolve("tokenizer.bin");
        tokenizer.save(tok.toString());
        var ready = PackedTokenCache.openOrBuild(temporary.resolve("cache"), corpus, files,
                tokenizer, tok, 16, 2, .2, 42);
        assertEquals(2, ready.tokenBytes());
        assertFalse(ready.reused());
        List<int[]> docs = new ArrayList<>();
        for (String text : texts) docs.add(tokenizer.encode(text, true));
        try (var expectedTrain = new DataLoader(tokenizer, 16, 2, false, false);
                var expectedVal = new DataLoader(tokenizer, 16, 2, false, false);
                var actualTrain = new DataLoader(tokenizer, 16, 2, false, false);
                var actualVal = new DataLoader(tokenizer, 16, 2, false, false)) {
            var stats = AllBooksTrain.packDocumentsIntoLoaders(docs, expectedTrain, expectedVal, 16, .2, 42);
            assertEquals(stats.trainTokens(), ready.trainTokens());
            assertEquals(stats.valTokens(), ready.valTokens());
            actualTrain.loadTokenCache(ready.train(), 2);
            actualVal.loadTokenCache(ready.validation(), 2);
            compareWindows(expectedVal, actualVal);
            for (int epoch = 0; epoch < 3; epoch++) {
                compareWindows(expectedTrain, actualTrain);
                expectedTrain.shuffle(false);
                actualTrain.shuffle(false);
                compareWindows(expectedTrain, actualTrain);
                expectedTrain.setCurrentIndex(4);
                actualTrain.setCurrentIndex(4);
                for (int i = 0; i < 3; i++) {
                    var a = expectedTrain.nextBatch();
                    var b = actualTrain.nextBatch();
                    assertArrayEquals(a.input.internalBuffer(), b.input.internalBuffer());
                    assertArrayEquals(a.target.internalBuffer(), b.target.internalBuffer());
                }
            }
            int windows = actualTrain.numSequences(), cursor = actualTrain.getCurrentIndex();
            actualTrain.close();
            assertEquals(windows, actualTrain.numSequences());
            assertEquals(cursor, actualTrain.getCurrentIndex());
        }
        Path abandoned = temporary.resolve("cache/.pending-" + ready.train().getParent().getFileName() + "-aborted");
        Files.createDirectory(abandoned);
        Files.writeString(abandoned.resolve("fragment"), "unfinished");
        var reused = PackedTokenCache.openOrBuild(temporary.resolve("cache"), corpus, files,
                tokenizer, tok, 16, 2, .2, 42);
        assertTrue(reused.reused());
        assertFalse(Files.exists(abandoned));
        // Same size and timestamp, different content: identity must still change.
        Path changed = files.getFirst();
        var timestamp = Files.getLastModifiedTime(changed);
        Files.writeString(changed, Files.readString(changed).replace("12345", "54321"));
        Files.setLastModifiedTime(changed, timestamp);
        var rebuilt = PackedTokenCache.openOrBuild(temporary.resolve("cache"), corpus, files,
                tokenizer, tok, 16, 2, .2, 42);
        assertFalse(rebuilt.reused());
        assertNotEquals(ready.train(), rebuilt.train());
        byte[] bytes = Files.readAllBytes(rebuilt.train());
        bytes[0] ^= 1;
        Files.write(rebuilt.train(), bytes);
        assertFalse(PackedTokenCache.openOrBuild(temporary.resolve("cache"), corpus, files,
                tokenizer, tok, 16, 2, .2, 42).reused());
    }

    @Test
    void mappedWindowSplitMatchesSmallCorpusFallback() throws Exception {
        Path corpus = Files.createDirectory(temporary.resolve("tiny"));
        Path text = corpus.resolve("one.txt");
        Files.writeString(text, "Повторяемый текст статьи. ".repeat(200));
        var tok = BPETokenizer.train(List.of(Files.readString(text)), 80);
        Path tokenizer = temporary.resolve("tok.bin");
        tok.save(tokenizer.toString());
        var ready = PackedTokenCache.openOrBuild(temporary.resolve("cache"), corpus, List.of(text),
                tok, tokenizer, 16, 2, .2, 42);
        try (var a = new DataLoader(tok, 16, 2, false, false);
                var b = new DataLoader(tok, 16, 2, false, false)) {
            a.loadPackedDocuments(new ArrayList<>(List.of(tok.encode(Files.readString(text), true))), new boolean[1], false);
            b.loadTokenCache(ready.train(), 2);
            var oldSplit = DataLoader.splitTrainValidation(a, .2, 42);
            var newSplit = DataLoader.splitTrainValidation(b, .2, 42);
            try (var oldTrain = oldSplit.train; var oldVal = oldSplit.validation;
                    var newTrain = newSplit.train; var newVal = newSplit.validation) {
                compareWindows(oldTrain, newTrain);
                compareWindows(oldVal, newVal);
            }
        }
    }

    @Test
    void unsigned16And32BitTokensSurviveMappedPrefetch() throws Exception {
        var tok = BPETokenizer.train(List.of("test"), 32);
        for (int width : new int[] {2, 4}) {
            Path file = temporary.resolve("tokens-" + width + ".bin");
            int[] ids = width == 2 ? new int[] {0, 32768, 65535, 42, 1}
                    : new int[] {0, 65536, 100000, 42, 1};
            try (var out = new java.io.DataOutputStream(Files.newOutputStream(file))) {
                for (int id : ids) {
                    if (width == 2) out.writeShort(id);
                    else out.writeInt(id);
                }
            }
            try (var loader = new DataLoader(tok, 2, 2, false, false)) {
                loader.loadTokenCache(file, width);
                var batch = java.util.concurrent.CompletableFuture.supplyAsync(loader::buildBatchNoAdvance).get();
                assertArrayEquals(new float[] {ids[0], ids[1], ids[2], ids[3]}, batch.input.internalBuffer());
                assertArrayEquals(new float[] {ids[1], ids[2], ids[3], ids[4]}, batch.target.internalBuffer());
                loader.advanceAfterPreparedBatch();
                assertFalse(loader.hasMore());
            }
        }
    }

    private static void compareWindows(DataLoader a, DataLoader b) {
        assertEquals(a.numSequences(), b.numSequences());
        var expected = a.copySequences();
        var actual = b.copySequences();
        for (int i = 0; i < expected.size(); i++) assertArrayEquals(expected.get(i), actual.get(i), "window " + i);
    }
}
