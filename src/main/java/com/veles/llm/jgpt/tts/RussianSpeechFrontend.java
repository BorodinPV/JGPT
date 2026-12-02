package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OrtException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.Normalizer;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Converts Russian text to the trained JGPT acoustic alphabet. */
public final class RussianSpeechFrontend implements AutoCloseable {
    private static final String VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ";
    private static final Pattern EXPLICIT_STRESS = Pattern.compile("([" + VOWELS + "])\u0301");
    private static final Pattern TECH_TOKEN = Pattern.compile(
            "(?<![\\w/@.])[A-Z]{2,5}(?![\\w/@]|\\.[a-zA-Z0-9])", Pattern.UNICODE_CHARACTER_CLASS);
    private static final Map<String, String> TECH = Map.ofEntries(
            Map.entry("API", "эй пи ай"), Map.entry("CPU", "си пи ю"), Map.entry("CUDA", "куда"),
            Map.entry("GPU", "джи пи ю"), Map.entry("HDMI", "эйч ди эм ай"),
            Map.entry("HTTP", "эйч ти ти пи"), Map.entry("HTTPS", "эйч ти ти пи эс"),
            Map.entry("RAM", "рэм"), Map.entry("RTX", "эр ти икс"), Map.entry("SSD", "эс эс ди"),
            Map.entry("TTS", "ти ти эс"), Map.entry("URL", "ю эр эль"),
            Map.entry("USB", "ю эс би"), Map.entry("VRAM", "ви рэм"));
    private final Map<Character, Integer> symbols = new HashMap<>();
    private final RussianNumberNormalizer numbers;
    private final WordAccentuation words;
    private final ContextAccentuation context;

    public RussianSpeechFrontend(Path directory) throws IOException, OrtException {
        Path tables = directory.resolve("java-frontend");
        for (String line : Files.readAllLines(tables.resolve("acoustic-symbols.tsv"))) {
            String[] fields = line.split("\t", -1);
            if (fields.length != 2 || fields[0].length() != 1) {
                throw new IOException("Malformed acoustic alphabet");
            }
            symbols.put(fields[0].charAt(0), Integer.parseInt(fields[1]));
        }
        if (!symbols.containsKey('|') || !symbols.containsKey('~')) {
            throw new IOException("Acoustic alphabet is missing sequence boundaries");
        }
        numbers = new RussianNumberNormalizer(tables.resolve("number-forms.tsv"));
        words = new WordAccentuation(new WordStressModel(directory.resolve("word-stress-java.bin")),
                directory.resolve("stress-exceptions.tsv"));
        context = new ContextAccentuation(tables, directory.resolve("homographs-java.onnx"));
    }

    void clarifyPrepositionK(int[] ids, int[] spans) {
        int k = symbols.getOrDefault('к', -1);
        int space = symbols.getOrDefault(' ', -1);
        int start = symbols.getOrDefault('|', -1);
        String consonants = "бвгджзйклмнпрстфхцчшщ";
        for (int i = 1; i + 2 < ids.length; i++) {
            int next = ids[i + 2];
            if (ids[i] == k && (ids[i - 1] == space || ids[i - 1] == start)
                    && ids[i + 1] == space && consonants.chars().anyMatch(
                    c -> symbols.getOrDefault((char) c, -1) == next)) {
                spans[i] = Math.max(4, spans[i]);
            }
        }
    }

    public int[] encode(String text) throws OrtException {
        String normalized = numbers.apply(text);
        normalized = TECH_TOKEN.matcher(normalized).replaceAll(
                match -> Matcher.quoteReplacement(TECH.getOrDefault(match.group(), match.group())));
        normalized = EXPLICIT_STRESS.matcher(Normalizer.normalize(normalized, Normalizer.Form.NFC))
                .replaceAll("+$1");
        normalized = normalized.strip().replaceAll("(?<=[,;:.!?])\\n", " ").replace("\n", ". ");
        normalized = normalized.toLowerCase(Locale.ROOT).replace('—', '–').replace('‑', '-');
        var cleaned = new StringBuilder(normalized.length());
        for (int i = 0; i < normalized.length(); i++) {
            char c = normalized.charAt(i);
            if (c != '|' && c != '~' && symbols.containsKey(c)) cleaned.append(c);
        }
        String pronounceable = cleaned.toString().replaceAll(" +", " ").strip();
        if (pronounceable.chars().noneMatch(c -> c >= 'а' && c <= 'я' || c == 'ё')) {
            throw new IllegalArgumentException("Expected pronounceable Russian text");
        }
        String accented = "|" + words.apply(context.apply(pronounceable)) + "~";
        return accented.chars().map(c -> symbols.getOrDefault((char) c, 1)).toArray();
    }

    @Override
    public void close() throws OrtException {
        context.close();
    }
}
