package com.veles.llm.jgpt.tts;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/** WordPiece tokenizer for the contextual pronunciation model. */
final class HomographTokenizer {
    private static final Pattern WHITESPACE = Pattern.compile("\\s+", Pattern.UNICODE_CHARACTER_CLASS);
    private final Map<String, Integer> vocabulary = new HashMap<>();
    private final Set<String> specialTokens;
    private final int unknown;
    private final int start;
    private final int end;
    final int padding;
    final int markerStart;
    final int markerEnd;

    HomographTokenizer(Path directory) throws IOException {
        try (var reader = Files.newBufferedReader(directory.resolve("wordpieces.tsv"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                int tab = line.lastIndexOf('\t');
                if (tab < 0) throw new IOException("Malformed homograph vocabulary");
                vocabulary.put(line.substring(0, tab), Integer.parseInt(line.substring(tab + 1)));
            }
        }
        specialTokens = Set.copyOf(Files.readAllLines(directory.resolve("special-tokens.tsv")));
        unknown = required("[UNK]");
        start = required("[CLS]");
        end = required("[SEP]");
        padding = required("[PAD]");
        markerStart = required("[HOMO]");
        markerEnd = required("[/HOMO]");
    }

    private int required(String token) throws IOException {
        Integer id = vocabulary.get(token);
        if (id == null) throw new IOException("Missing homograph vocabulary token: " + token);
        return id;
    }

    long[] encode(String text) {
        var ids = new ArrayList<Integer>();
        ids.add(start);
        for (String token : WHITESPACE.split(text.strip())) {
            if (specialTokens.contains(token)) {
                wordpieces(token, ids);
                continue;
            }
            int position = 0;
            for (int i = 0; i < token.length(); i++) {
                char c = token.charAt(i);
                if (c >= '!' && c <= '/' || c >= ':' && c <= '@'
                        || c >= '[' && c <= '`' || c >= '{' && c <= '~') {
                    if (position < i) wordpieces(token.substring(position, i), ids);
                    wordpieces(token.substring(i, i + 1), ids);
                    position = i + 1;
                }
            }
            if (position < token.length()) wordpieces(token.substring(position), ids);
        }
        ids.add(end);
        return ids.stream().mapToLong(Integer::longValue).toArray();
    }

    private void wordpieces(String word, ArrayList<Integer> ids) {
        int initialSize = ids.size();
        if (word.length() > 100) {
            ids.add(unknown);
            return;
        }
        for (int from = 0; from < word.length();) {
            Integer id = null;
            int to = word.length();
            for (; to > from; to--) {
                String candidate = (from == 0 ? "" : "##") + word.substring(from, to);
                id = vocabulary.get(candidate);
                if (id != null) break;
            }
            if (id == null) {
                ids.subList(initialSize, ids.size()).clear();
                ids.add(unknown);
                return;
            }
            ids.add(id);
            from = to;
        }
    }
}
