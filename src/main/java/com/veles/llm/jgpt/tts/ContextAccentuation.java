package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OrtException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/** Resolves Russian homographs using local phrase rules and the contextual model. */
public final class ContextAccentuation implements AutoCloseable {
    private static final int FLAGS = Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE;
    private static final int CONTEXT = 150;
    private static final Pattern WORD = Pattern.compile("(?=.*[а-яё])[а-яё+]+", FLAGS);
    private final HomographTokenizer tokenizer;
    private final Map<String, String[]> alternatives = new HashMap<>();
    private final Map<String, PhraseRule> phrases = new HashMap<>();
    private final HomographModel model;

    public ContextAccentuation(Path directory, Path modelPath) throws IOException, OrtException {
        tokenizer = new HomographTokenizer(directory);
        for (String line : Files.readAllLines(directory.resolve("homographs.tsv"))) {
            String[] fields = line.split("\t", -1);
            if (fields.length < 3) throw new IOException("Invalid homograph variants");
            alternatives.put(fields[0], Arrays.copyOfRange(fields, 1, fields.length));
        }
        for (String line : Files.readAllLines(directory.resolve("homograph-phrases.tsv"))) {
            String[] fields = line.split("\t", -1);
            if (fields.length < 3) throw new IOException("Invalid contextual phrase");
            var pattern = Pattern.compile(fields[1], FLAGS);
            String[] forms = Arrays.copyOfRange(fields, 2, fields.length);
            if (pattern.matcher("").groupCount() != forms.length) {
                throw new IOException("Invalid phrase variant count for " + fields[0]);
            }
            phrases.put(fields[0], new PhraseRule(pattern, forms));
        }
        model = new HomographModel(modelPath);
    }

    public String apply(String text) throws OrtException {
        var candidates = WORD.matcher(text);
        var changes = new ArrayList<Choice>();
        var requests = new ArrayList<long[]>();
        while (candidates.find()) {
            String word = candidates.group();
            String lower = word.toLowerCase(Locale.ROOT);
            String[] variants = alternatives.get(lower);
            var phrase = phrases.get(lower);
            if (variants == null && phrase == null) continue;
            String left = cleanContext(text.substring(0, candidates.start()), true);
            String right = cleanContext(text.substring(candidates.end()), false);
            left = left.substring(Math.max(0, left.length() - CONTEXT));
            right = right.substring(0, Math.min(right.length(), CONTEXT));
            String marked = (left + " [HOMO] " + lower + " [/HOMO] " + right).strip();
            String fixed = phrase == null ? null : phrase.pronunciation(marked);
            if (fixed != null) {
                changes.add(new Choice(candidates.start(), candidates.end(), word, new String[]{fixed}, -1));
            } else if (variants != null) {
                changes.add(new Choice(candidates.start(), candidates.end(), word, variants, requests.size()));
                requests.add(tokenizer.encode(marked));
            }
        }
        float[] logits = requests.isEmpty() ? new float[0] : score(requests);
        var result = new StringBuilder(text.length());
        int offset = 0;
        for (var choice : changes) {
            int index = choice.request >= 0 && logits[choice.request] > 0 ? 1 : 0;
            result.append(text, offset, choice.start);
            result.append(restoreCase(choice.raw, choice.variants[index]));
            offset = choice.end;
        }
        return result.append(text, offset, text.length()).toString();
    }

    private float[] score(ArrayList<long[]> requests) throws OrtException {
        int width = requests.stream().mapToInt(ids -> ids.length).max().orElseThrow();
        long[][] batch = new long[requests.size()][width];
        long[] starts = new long[requests.size()];
        long[] ends = new long[requests.size()];
        for (int i = 0; i < requests.size(); i++) {
            long[] ids = requests.get(i);
            starts[i] = -1;
            ends[i] = -1;
            for (int j = 0; j < ids.length; j++) {
                if (ids[j] == tokenizer.markerStart && starts[i] == -1) starts[i] = j;
                if (ids[j] == tokenizer.markerEnd && ends[i] == -1) ends[i] = j;
            }
            System.arraycopy(ids, 0, batch[i], 0, ids.length);
            Arrays.fill(batch[i], ids.length, width, tokenizer.padding);
        }
        return model.logits(batch, starts, ends);
    }

    private static String cleanContext(String text, boolean left) {
        String clean = text.replaceAll("(?U)[^a-zA-Zа-яА-ЯёЁ0-9\\s.!?,\\-]", "")
                .replaceAll("(?U)\\s+", " ")
                .replaceAll("-{2,}", " - ")
                .replaceAll("([.!?])\\1+", "$1")
                .replaceAll(",{2,}", ",")
                .replaceAll(" +([.,!?])", "$1")
                .replaceAll("([.!?])\\1+", "$1")
                .replaceAll(",{2,}", ",")
                .replaceAll("([.,!?])(?=\\S)", "$1 ")
                .replaceAll(" +", " ").strip();
        if (left) clean = clean.replaceFirst("^[ .,!?-]+", "");
        if (clean.isEmpty()) return clean;
        clean = (left ? Character.toUpperCase(clean.charAt(0)) : clean.charAt(0))
                + clean.substring(1).toLowerCase(Locale.ROOT);
        if (!left && ".!?".indexOf(clean.charAt(clean.length() - 1)) < 0) clean += ".";
        return clean;
    }

    private static String restoreCase(String raw, String accented) {
        var result = new StringBuilder(accented.length());
        int index = 0;
        for (int i = 0; i < accented.length(); i++) {
            char c = accented.charAt(i);
            if (c == '+') result.append(c);
            else if (index < raw.length()) {
                result.append(Character.isLowerCase(raw.charAt(index++))
                        ? Character.toLowerCase(c) : Character.toUpperCase(c));
            }
        }
        return result.toString();
    }

    @Override
    public void close() throws OrtException {
        model.close();
    }

    private record Choice(int start, int end, String raw, String[] variants, int request) {}

    private record PhraseRule(Pattern pattern, String[] forms) {
        String pronunciation(String text) {
            var match = pattern.matcher(text);
            if (match.find()) {
                for (int i = 0; i < forms.length; i++) {
                    if (match.group(i + 1) != null) return forms[i];
                }
            }
            return null;
        }
    }
}
