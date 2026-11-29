package com.veles.llm.jgpt.data;

import java.nio.file.*;
import java.util.Comparator;

/** Build/verify the LM cache without starting a trainer or writing runtime state. */
public final class TokenCachePrepare {
    public static void main(String[] args) throws Exception {
        if (args.length != 3) throw new IllegalArgumentException("Usage: corpus tokenizer cache");
        Path corpus = Path.of(args[0]).toAbsolutePath();
        Path tokenizerFile = Path.of(args[1]).toAbsolutePath();
        try (var files = Files.walk(corpus)) {
            var sorted = files.filter(Files::isRegularFile).filter(p -> p.toString().endsWith(".txt"))
                    .sorted(Comparator.comparing(Path::toString)).toList();
            var prepared = PackedTokenCache.openOrBuild(Path.of(args[2]), corpus, sorted,
                    BPETokenizer.load(tokenizerFile.toString()), tokenizerFile, 1024, 4, 0.05, 42);
            System.out.println(prepared);
        }
    }
}
