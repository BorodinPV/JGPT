package com.veles.llm.jgpt.tts;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/** Applies word-level accent and ё rules after contextual accentuation. */
public final class WordAccentuation {
    private static final String VOWELS = "аоуыэиеяёю";
    private static final Pattern DELIMITER = Pattern.compile("[\\s.,!?;:<>=()/\\\\]+",
            Pattern.UNICODE_CHARACTER_CLASS);
    private static final Pattern NON_RUSSIAN = Pattern.compile("[^а-яё]");
    private final WordStressModel model;
    private final Map<String, ExceptionEntry> exceptions;

    public WordAccentuation(WordStressModel model, Path exceptionFile) throws IOException {
        this.model = model;
        exceptions = new HashMap<>();
        try (var reader = Files.newBufferedReader(exceptionFile)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String[] columns = line.split("\t", -1);
                if (columns.length != 3 || columns[0].isEmpty()) {
                    throw new IOException("Malformed stress exception");
                }
                var entry = new ExceptionEntry(Integer.parseInt(columns[1]), Integer.parseInt(columns[2]));
                if (entry.stress < 0 || entry.stress >= columns[0].length()
                        || entry.yo < -1 || entry.yo >= columns[0].length()) {
                    throw new IOException("Invalid stress exception: " + columns[0]);
                }
                if (exceptions.put(columns[0], entry) != null) {
                    throw new IOException("Duplicate stress exception: " + columns[0]);
                }
            }
        }
    }

    public String apply(String text) {
        var matcher = DELIMITER.matcher(text);
        var accented = new StringBuilder(text.length());
        int offset = 0;
        while (matcher.find()) {
            appendWords(accented, text.substring(offset, matcher.start()));
            accented.append(matcher.group());
            offset = matcher.end();
        }
        appendWords(accented, text.substring(offset));
        return accented.toString();
    }

    private void appendWords(StringBuilder out, String token) {
        String[] parts = token.split("-", -1);
        for (int i = 0; i < parts.length - 1; i++) {
            out.append(accentuate(parts[i] + "-"));
        }
        String last = parts[parts.length - 1];
        out.append(parts.length > 1 && last.equals("то") ? last : accentuate(last));
    }

    private String accentuate(String raw) {
        String lower = raw.toLowerCase(Locale.ROOT);
        String clean = NON_RUSSIAN.matcher(lower).replaceAll("");
        if (clean.isEmpty()) return raw;
        boolean stressed = raw.indexOf('+') >= 0;
        if (lower.indexOf('ё') >= 0) {
            if (stressed) return raw;
            return raw.replace("ё", "+ё").replace("Ё", "+Ё");
        }
        ExceptionEntry exception = exceptions.get(clean);
        if (exception != null) return applyException(raw, stressed, exception);

        var vowels = new ArrayList<Integer>();
        var candidates = new ArrayList<Integer>();
        var explicit = new ArrayList<Integer>();
        for (int i = 0; i < lower.length(); i++) {
            char c = lower.charAt(i);
            if (VOWELS.indexOf(c) >= 0) vowels.add(i);
            if (c == 'е') candidates.add(i);
            if (c == '+') explicit.add(vowels.size());
        }
        if (vowels.isEmpty()) return raw;
        var prediction = model.predict(clean);
        var stress = winner(prediction.stressLogits());
        var yo = winner(prediction.yoLogits());
        List<Integer> positions = stressed ? explicit : List.of(stress.index);
        var result = new StringBuilder(raw);
        if (yo.confident && yo.index > 0 && yo.index <= candidates.size()) {
            int yoPosition = candidates.get(yo.index - 1);
            for (int ordinal : positions) {
                if (ordinal < vowels.size() && vowels.get(ordinal) == yoPosition) {
                    putYo(result, yoPosition);
                    break;
                }
            }
        }
        if (!stressed && vowels.size() == 1) {
            result.insert(vowels.getFirst().intValue(), '+');
        } else if (!stressed && stress.confident && stress.index < vowels.size()) {
            result.insert(vowels.get(stress.index).intValue(), '+');
        }
        return result.toString();
    }

    private static String applyException(String raw, boolean stressed, ExceptionEntry entry) {
        var result = new StringBuilder(raw);
        if (!stressed) {
            if (entry.yo >= 0) putYo(result, entry.yo);
            return result.insert(entry.stress, '+').toString();
        }
        int index = entry.yo + 1;
        if (entry.yo >= 0 && index < result.length() && result.charAt(index) == '+') {
            result.deleteCharAt(index);
            putYo(result, entry.yo);
            result.insert(index, '+');
        }
        return result.toString();
    }

    private static void putYo(StringBuilder text, int index) {
        text.setCharAt(index, Character.isLowerCase(text.charAt(index)) ? 'ё' : 'Ё');
    }

    private static Winner winner(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        double sum = 0;
        for (float value : logits) sum += Math.exp(value - logits[best]);
        return new Winner(best, sum < 2);
    }

    private record Winner(int index, boolean confident) {}
    private record ExceptionEntry(int stress, int yo) {}
}
