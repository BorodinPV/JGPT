package com.veles.llm.jgpt.data;

import java.io.EOFException;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.IntStream;
import java.util.regex.Pattern;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * BPE (Byte Pair Encoding): обучение на частотах пар символов, кодирование по списку merge.
 */
public final class BPETokenizer {

    private static final Logger log = LoggerFactory.getLogger(BPETokenizer.class);

    public static final String PAD_TOKEN = "<pad>";
    public static final String UNK_TOKEN = "<unk>";
    public static final String BOS_TOKEN = "<bos>";
    public static final String EOS_TOKEN = "<eos>";
    public static final String USER_TOKEN = "<user>";
    public static final String ASSISTANT_TOKEN = "<assistant>";

    private static final String[] SPECIAL_TOKENS = {
        PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, USER_TOKEN, ASSISTANT_TOKEN
    };

    private static final String WORD_END = "</w>";
    /**
     * Буквы целым куском, цифры отдельно от букв, пунктуация и пробелы отдельно.
     * {@code 2+2} → {@code 2}, {@code +}, {@code 2}.
     */
    private static final Pattern WORD_PATTERN = Pattern.compile("(?U)\\p{L}+|\\d+|[^\\p{L}\\d\\s]|\\s+");

    /** Одна словоформа в обучении: последовательность символов + счётчик вхождений. */
    private static final class WordCount {
        final ArrayList<String> symbols;
        final long freq;

        WordCount(ArrayList<String> symbols, long freq) {
            this.symbols = symbols;
            this.freq = freq;
        }
    }

    private final Map<String, Integer> tokenToIdMap;
    private final Map<Integer, String> idToTokenMap;
    private final List<String[]> merges;
    private final Pattern wordPattern;
    private final int targetVocabSize;
    /** {@code true} — как старые 37L BPE (весь текст в нижний регистр). */
    private final boolean lowercase;

    /**
     * Индекс слияния по паре «left\u0000right» → rank (0 = наивысший приоритет).
     * Позволяет заменить O(M×W) перебор всех слияний на O(W²) поиск минимального ранга.
     * Перестраивается из {@link #merges} при конструировании и после загрузки.
     */
    private Map<String, Integer> mergeRanks;

    public BPETokenizer(int vocabSize) {
        this(vocabSize, lowercaseFromEnv());
    }

    BPETokenizer(int vocabSize, boolean lowercase) {
        this.targetVocabSize = vocabSize;
        this.tokenToIdMap = new HashMap<>();
        this.idToTokenMap = new HashMap<>();
        this.merges = new ArrayList<>();
        this.wordPattern = WORD_PATTERN;
        this.mergeRanks = new HashMap<>();
        this.lowercase = lowercase;

        addSpecialToken(PAD_TOKEN, 0);
        addSpecialToken(UNK_TOKEN, 1);
        addSpecialToken(BOS_TOKEN, 2);
        addSpecialToken(EOS_TOKEN, 3);
        addSpecialToken(USER_TOKEN, 4);
        addSpecialToken(ASSISTANT_TOKEN, 5);
    }

    private BPETokenizer(
            int targetVocabSize,
            Map<String, Integer> stoi,
            Map<Integer, String> itos,
            List<String[]> merges,
            boolean lowercase) {
        this.targetVocabSize = targetVocabSize;
        this.tokenToIdMap = new HashMap<>(stoi);
        this.idToTokenMap = new HashMap<>(itos);
        this.merges = new ArrayList<>(merges);
        this.wordPattern = WORD_PATTERN;
        this.mergeRanks = buildMergeRanks(this.merges);
        this.lowercase = lowercase;
    }

    static boolean lowercaseFromEnv() {
        String e = System.getenv("JGPT_BPE_LOWERCASE");
        if (e == null || e.isBlank()) {
            return true;
        }
        String t = e.trim();
        return "1".equals(t) || "true".equalsIgnoreCase(t);
    }

    public boolean lowercase() {
        return lowercase;
    }

    public boolean hasChatRoleTokens() {
        return tokenToIdMap.containsKey(USER_TOKEN) && tokenToIdMap.containsKey(ASSISTANT_TOKEN);
    }

    public int userId() {
        Integer id = tokenToIdMap.get(USER_TOKEN);
        return id != null ? id : tokenToIdMap.get(UNK_TOKEN);
    }

    public int assistantId() {
        Integer id = tokenToIdMap.get(ASSISTANT_TOKEN);
        return id != null ? id : tokenToIdMap.get(UNK_TOKEN);
    }

    private static Map<String, Integer> buildMergeRanks(List<String[]> merges) {
        Map<String, Integer> ranks = HashMap.newHashMap(merges.size());
        for (int i = 0; i < merges.size(); i++) {
            ranks.put(merges.get(i)[0] + '\0' + merges.get(i)[1], i);
        }
        return ranks;
    }

    private void addSpecialToken(String token, int id) {
        tokenToIdMap.put(token, id);
        idToTokenMap.put(id, token);
    }

    private void addTokenIfRoom(String token, int vocabSize) {
        if (tokenToIdMap.containsKey(token) || tokenToIdMap.size() >= vocabSize) {
            return;
        }
        int id = tokenToIdMap.size();
        tokenToIdMap.put(token, id);
        idToTokenMap.put(id, token);
    }

    public static BPETokenizer train(List<String> texts, int vocabSize) {
        return train(texts, vocabSize, lowercaseFromEnv());
    }

    public static BPETokenizer train(List<String> texts, int vocabSize, boolean lowercase) {
        BPETokenizer tokenizer = new BPETokenizer(vocabSize, lowercase);

        Map<String, Long> wordFreqs = new HashMap<>();
        for (String text : texts) {
            tokenizer.countWords(text, wordFreqs);
        }
        tokenizer.trainFromWordCounts(wordFreqs);
        return tokenizer;
    }

    /** Read a bounded batch of documents at a time and count words in parallel. */
    public static BPETokenizer trainFiles(List<Path> files, int vocabSize) throws IOException {
        BPETokenizer tokenizer = new BPETokenizer(vocabSize, lowercaseFromEnv());
        Map<String, Long> wordFreqs = new HashMap<>();
        int filesPerTask = 64;
        int tasksPerBatch = Math.max(1, Runtime.getRuntime().availableProcessors());
        int filesPerBatch = filesPerTask * tasksPerBatch;
        int nextReport = 100_000;
        try {
            for (int start = 0; start < files.size(); start += filesPerBatch) {
                int end = Math.min(files.size(), start + filesPerBatch);
                int batchStart = start;
                var counts = IntStream.range(0, (end - start + filesPerTask - 1) / filesPerTask)
                        .parallel()
                        .mapToObj(task -> {
                            int first = batchStart + task * filesPerTask;
                            Map<String, Long> local = new HashMap<>();
                            for (int i = first; i < Math.min(end, first + filesPerTask); i++) {
                                Path file = files.get(i);
                                try {
                                    tokenizer.countWords(new String(Files.readAllBytes(file), StandardCharsets.UTF_8), local);
                                } catch (IOException e) {
                                    throw new UncheckedIOException(e);
                                }
                            }
                            return local;
                        }).toList();
                for (Map<String, Long> local : counts) {
                    local.forEach((word, count) -> wordFreqs.merge(word, count, Long::sum));
                }
                if (end >= nextReport || end == files.size()) {
                    log.info("[BPE] документы: {} / {}, уникальных слов: {}", end, files.size(), wordFreqs.size());
                    nextReport = end + 100_000;
                }
            }
        } catch (UncheckedIOException e) {
            throw e.getCause();
        }
        tokenizer.trainFromWordCounts(wordFreqs);
        return tokenizer;
    }

    private void countWords(String text, Map<String, Long> counts) {
        String normalized = lowercase ? text.toLowerCase(Locale.ROOT) : text;
        for (String piece : splitSpecialAndText(normalized)) {
            if (isSpecialToken(piece)) {
                continue;
            }
            var matcher = wordPattern.matcher(piece);
            while (matcher.find()) {
                String word = matcher.group();
                if (!word.isBlank()) {
                    counts.merge(word, 1L, Long::sum);
                }
            }
        }
    }

    private void trainFromWordCounts(Map<String, Long> wordFreqs) {
        log.info("Уникальных слов (после нормализации): {}", wordFreqs.size());

        long[] symbolCounts = new long[Character.MAX_VALUE + 1];
        wordFreqs.forEach((word, count) -> {
            for (int i = 0; i < word.length(); i++) {
                symbolCounts[word.charAt(i)] += count;
            }
        });
        List<Integer> alphabet = IntStream.range(0, symbolCounts.length)
                .filter(symbol -> symbolCounts[symbol] > 0).boxed().toList();
        int available = targetVocabSize - tokenToIdMap.size();
        if (alphabet.size() > 2048 || alphabet.size() > available - 2) {
            // Leave room for merges even in multilingual corpora with many rare characters.
            int limit = Math.min(2048, Math.max(0, (available - 2) / 2));
            alphabet = alphabet.stream()
                    .sorted(Comparator.<Integer>comparingLong(symbol -> symbolCounts[symbol]).reversed()
                            .thenComparingInt(Integer::intValue))
                    .limit(limit).toList();
        }
        for (int symbol : alphabet) {
            addTokenIfRoom(String.valueOf((char) symbol), targetVocabSize);
        }
        addTokenIfRoom(" ", targetVocabSize);
        addTokenIfRoom(WORD_END, targetVocabSize);
        log.info("Начальный размер словаря (символы/части слов): {}", tokenToIdMap.size());

        int numMerges = Math.max(0, targetVocabSize - tokenToIdMap.size());
        if (numMerges > 0) {
            PairIndex index = new PairIndex(wordFreqs, tokenToIdMap.keySet());
            for (int mergeIdx = 0; tokenToIdMap.size() < targetVocabSize && !index.ranked.isEmpty(); mergeIdx++) {
                PairCount best = index.ranked.first();
                String a = best.pair.left();
                String b = best.pair.right();
                String merged = a + b;
                long frequency = best.frequency;

                addTokenIfRoom(merged, targetVocabSize);
                merges.add(new String[] {a, b});
                mergeRanks.put(a + '\0' + b, merges.size() - 1);
                index.merge(best, merged);

                if (mergeIdx % 100 == 0) {
                    log.info("  слияние {}/{}: «{}» + «{}» → «{}» (частота пары {})",
                            mergeIdx, numMerges, a, b, merged, frequency);
                }
            }
        }
        log.info("Итоговый размер словаря после BPE: {}", tokenToIdMap.size());
    }

    /**
     * Для обучения/хранения целых документов: {@code addSpecialTokens=true} даёт {@code <bos> … <eos>}.
     * Для авторегрессии используйте {@link #encodePrompt}: {@code <eos>} в конце промпта значит «текст кончился».
     */
    public int[] encode(String text, boolean addSpecialTokens) {
        return encode(text, addSpecialTokens, addSpecialTokens);
    }

    /** {@code <bos>} + текст, без {@code <eos>} — продолжение ещё не закончено. */
    public int[] encodePrompt(String text) {
        return encode(text, true, false);
    }

    public int[] encode(String text, boolean addBos, boolean addEos) {
        List<Integer> tokens = new ArrayList<>();
        if (addBos) {
            tokens.add(tokenToIdMap.get(BOS_TOKEN));
        }
        if (text != null && !text.isEmpty()) {
            for (String piece : splitSpecialAndText(text)) {
                if (isSpecialToken(piece) && tokenToIdMap.containsKey(piece)) {
                    tokens.add(tokenToIdMap.get(piece));
                    continue;
                }
                String normalized = lowercase ? piece.toLowerCase(Locale.ROOT) : piece;
                String[] words =
                        wordPattern.matcher(normalized).results()
                                .map(m -> m.group())
                                .toArray(String[]::new);
                for (String word : words) {
                    if (word.isEmpty()) {
                        continue;
                    }
                    List<String> wordTokens = new ArrayList<>();
                    for (int i = 0; i < word.length(); i++) {
                        wordTokens.add(String.valueOf(word.charAt(i)));
                    }
                    wordTokens.add(WORD_END);
                    applyMerges(wordTokens);
                    for (String token : wordTokens) {
                        Integer id = tokenToIdMap.get(token);
                        tokens.add(id != null ? id : tokenToIdMap.get(UNK_TOKEN));
                    }
                }
            }
        }
        if (addEos) {
            tokens.add(tokenToIdMap.get(EOS_TOKEN));
        }
        int[] result = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) {
            result[i] = tokens.get(i);
        }
        return result;
    }

    private List<String> splitSpecialAndText(String text) {
        List<String> out = new ArrayList<>();
        int i = 0;
        while (i < text.length()) {
            String spec = specialAt(text, i);
            if (spec != null) {
                out.add(spec);
                i += spec.length();
                continue;
            }
            int next = nextSpecialIndex(text, i);
            out.add(text.substring(i, next));
            i = next;
        }
        return out;
    }

    private String specialAt(String text, int i) {
        String best = null;
        for (String spec : SPECIAL_TOKENS) {
            if (!tokenToIdMap.containsKey(spec)) {
                continue;
            }
            if (text.startsWith(spec, i) && (best == null || spec.length() > best.length())) {
                best = spec;
            }
        }
        return best;
    }

    private int nextSpecialIndex(String text, int from) {
        int best = text.length();
        for (String spec : SPECIAL_TOKENS) {
            if (!tokenToIdMap.containsKey(spec)) {
                continue;
            }
            int at = text.indexOf(spec, from);
            if (at >= 0 && at < best) {
                best = at;
            }
        }
        return best;
    }

    private static boolean isSpecialToken(String piece) {
        for (String spec : SPECIAL_TOKENS) {
            if (spec.equals(piece)) {
                return true;
            }
        }
        return false;
    }

    /** Применяет merge в том же порядке, что при обучении. */
    private void applyMerges(List<String> wordTokens) {
        // Быстрый BPE: ищем пару с минимальным рангом слияния и применяем,
        // пока есть применимые слияния. O(W²) на слово вместо O(M×W).
        while (wordTokens.size() > 1) {
            int minRank = Integer.MAX_VALUE;
            int minIdx = -1;
            for (int i = 0; i < wordTokens.size() - 1; i++) {
                Integer rank = mergeRanks.get(wordTokens.get(i) + '\0' + wordTokens.get(i + 1));
                if (rank != null && rank < minRank) {
                    minRank = rank;
                    minIdx = i;
                }
            }
            if (minIdx == -1) {
                break;
            }
            wordTokens.set(minIdx, wordTokens.get(minIdx) + wordTokens.get(minIdx + 1));
            wordTokens.remove(minIdx + 1);
        }
    }

    public String decode(int[] tokens) {
        StringBuilder sb = new StringBuilder();
        boolean pendingSpace = false;
        for (int idx = 0; idx < tokens.length; idx++) {
            String token = idToTokenMap.get(tokens[idx]);
            if (token == null) {
                continue;
            }

            if (token.equals(PAD_TOKEN)
                    || token.equals(BOS_TOKEN)
                    || token.equals(EOS_TOKEN)
                    || token.equals(USER_TOKEN)
                    || token.equals(ASSISTANT_TOKEN)) {
                continue;
            }
            if (token.equals(UNK_TOKEN)) {
                if (pendingSpace && !sb.isEmpty()) {
                    sb.append(' ');
                }
                sb.append('?');
                pendingSpace = false;
                continue;
            }

            boolean wordEnd = token.endsWith(WORD_END);
            String core = wordEnd ? token.substring(0, token.length() - WORD_END.length()) : token;
            // После </w> ждём пробел перед следующим «словом». Если следующий токен сам — пробельная
            // словоформа (пробелы как отдельный матч \\s+), в core уже есть пробел — не дублировать.
            // Пунктуация — отдельные словоформы (WORD_PATTERN), исходный пробел вокруг неё потерян:
            // восстанавливаем типографикой — нет пробела перед закрывающими знаками и после открывающих.
            boolean glueLeft = core.length() == 1 && NO_SPACE_BEFORE.indexOf(core.charAt(0)) >= 0;
            boolean glueRight = core.length() == 1 && NO_SPACE_AFTER.indexOf(core.charAt(0)) >= 0;
            // Дефис/апостроф между буквами — внутри слова («кто-то», «д'Артаньян»): без пробелов с обеих сторон.
            if (core.length() == 1
                    && INTRA_WORD.indexOf(core.charAt(0)) >= 0
                    && !sb.isEmpty()
                    && Character.isLetterOrDigit(sb.charAt(sb.length() - 1))
                    && nextStartsWithLetterOrDigit(tokens, idx + 1)) {
                glueLeft = true;
                glueRight = true;
            }
            // Унарный минус/плюс перед числом («-5», «+3»): после знака пробела нет.
            if (core.length() == 1
                    && (core.charAt(0) == '-' || core.charAt(0) == '+')
                    && (sb.isEmpty() || !Character.isLetterOrDigit(sb.charAt(sb.length() - 1)))
                    && nextStartsWithDigit(tokens, idx + 1)) {
                glueRight = true;
            }
            if (pendingSpace
                    && !glueLeft
                    && !sb.isEmpty()
                    && (core.isEmpty() || !Character.isWhitespace(core.charAt(0)))) {
                sb.append(' ');
            }
            sb.append(core);
            // Сбрасываем pendingSpace если токен состоит только из пробелов —
            // иначе следующий токен получит лишний пробел.
            pendingSpace = wordEnd && !core.isBlank() && !glueRight;
        }
        return sb.toString();
    }

    /** Знаки, перед которыми при decode пробел не ставится. */
    private static final String NO_SPACE_BEFORE = ",.;:!?)]}»…%\u201D\u2019";
    /** Знаки, после которых при decode пробел не ставится. */
    private static final String NO_SPACE_AFTER = "([{«\u201C\u2018";
    /** Знаки, которые между двумя буквами/цифрами считаются частью слова. */
    private static final String INTRA_WORD = "-'\u2019";

    private boolean nextStartsWithLetterOrDigit(int[] tokens, int from) {
        char c = nextVisibleChar(tokens, from);
        return c != 0 && Character.isLetterOrDigit(c);
    }

    private boolean nextStartsWithDigit(int[] tokens, int from) {
        char c = nextVisibleChar(tokens, from);
        return c != 0 && Character.isDigit(c);
    }

    /** Первый символ следующего обычного токена; {@code 0} — конец или спец-токен. */
    private char nextVisibleChar(int[] tokens, int from) {
        for (int k = from; k < tokens.length; k++) {
            String t = idToTokenMap.get(tokens[k]);
            if (t == null) {
                continue;
            }
            if (isSpecialToken(t) || t.isEmpty()) {
                return 0;
            }
            return t.charAt(0);
        }
        return 0;
    }

    public void save(String path) throws IOException {
        try (java.io.OutputStream fos = new FileOutputStream(path)) {
            save(fos);
        }
    }

    /** Запись в поток без его закрытия (для generation-store: поток принадлежит вызывающему). */
    public void save(java.io.OutputStream out) throws IOException {
        ObjectOutputStream oos = new ObjectOutputStream(out);
        oos.writeObject(tokenToIdMap);
        oos.writeObject(idToTokenMap);
        oos.writeObject(merges);
        oos.writeInt(targetVocabSize);
        oos.writeBoolean(lowercase);
        oos.flush();
    }

    public static BPETokenizer load(String path) throws IOException, ClassNotFoundException {
        try (ObjectInputStream in = new ObjectInputStream(new FileInputStream(path))) {
            @SuppressWarnings("unchecked")
            Map<String, Integer> stoi = (Map<String, Integer>) in.readObject();
            @SuppressWarnings("unchecked")
            Map<Integer, String> itos = (Map<Integer, String>) in.readObject();
            @SuppressWarnings("unchecked")
            List<String[]> mergeList = (List<String[]>) in.readObject();
            int savedTarget = in.readInt();
            boolean savedLower = true;
            try {
                savedLower = in.readBoolean();
            } catch (EOFException _) {
                savedLower = true;
            }
            return new BPETokenizer(savedTarget, stoi, itos, mergeList, savedLower);
        }
    }

    public int getVocabSize() {
        return tokenToIdMap.size();
    }

    public int padId() {
        return tokenToIdMap.get(PAD_TOKEN);
    }

    public int bosId() {
        return tokenToIdMap.get(BOS_TOKEN);
    }

    public int eosId() {
        return tokenToIdMap.get(EOS_TOKEN);
    }

    public int getTargetVocabSize() {
        return targetVocabSize;
    }

    public int tokenToId(String token) {
        return tokenToIdMap.getOrDefault(token, tokenToIdMap.get(UNK_TOKEN));
    }

    public String idToToken(int id) {
        return idToTokenMap.getOrDefault(id, UNK_TOKEN);
    }

    private record Pair(String left, String right) {}

    private static final class PairCount {
        final Pair pair;
        final Set<WordCount> words = new HashSet<>();
        long frequency;

        PairCount(Pair pair) {
            this.pair = pair;
        }
    }

    /** Weighted occurrence counts and the words to revisit when a pair is merged. */
    private static final class PairIndex {
        private final Map<Pair, PairCount> counts = new HashMap<>();
        private final TreeSet<PairCount> ranked = new TreeSet<>(
                Comparator.<PairCount>comparingLong(count -> count.frequency).reversed()
                        .thenComparing(count -> count.pair.left())
                        .thenComparing(count -> count.pair.right()));

        PairIndex(Map<String, Long> wordFreqs, Set<String> alphabet) {
            var words = wordFreqs.entrySet().iterator();
            Map<Character, String> symbols = new HashMap<>();
            while (words.hasNext()) {
                var entry = words.next();
                String text = entry.getKey();
                ArrayList<String> parts = new ArrayList<>(text.length() + 1);
                for (int i = 0; i < text.length(); i++) {
                    parts.add(symbols.computeIfAbsent(text.charAt(i), String::valueOf));
                }
                parts.add(WORD_END);
                if (alphabet.containsAll(parts)) {
                    update(new WordCount(parts, entry.getValue()), true, null);
                }
                words.remove();
            }
            counts.values().stream().filter(count -> count.frequency > 1).forEach(ranked::add);
        }

        void merge(PairCount best, String merged) {
            List<WordCount> affected = new ArrayList<>(best.words);
            Set<PairCount> changed = new HashSet<>();
            for (WordCount word : affected) {
                update(word, false, changed);
                applyMergeToSymbols(word.symbols, best.pair.left(), best.pair.right(), merged);
                update(word, true, changed);
            }
            for (PairCount count : changed) {
                if (count.frequency == 0) {
                    counts.remove(count.pair);
                } else if (count.frequency > 1) {
                    ranked.add(count);
                }
            }
        }

        private void update(WordCount word, boolean add, Set<PairCount> changed) {
            List<String> symbols = word.symbols;
            for (int i = 1; i < symbols.size(); i++) {
                Pair pair = new Pair(symbols.get(i - 1), symbols.get(i));
                PairCount count = add ? counts.computeIfAbsent(pair, PairCount::new) : counts.get(pair);
                // Remove from the ranking before changing its ordering key, once per merge.
                if (changed != null && changed.add(count) && count.frequency > 1) {
                    ranked.remove(count);
                }
                if (add) {
                    count.words.add(word);
                    count.frequency += word.freq;
                } else {
                    count.words.remove(word);
                    count.frequency -= word.freq;
                }
            }
        }
    }

    private static void applyMergeToSymbols(ArrayList<String> syms, String a, String b, String merged) {
        int w = 0;
        int r = 0;
        int n = syms.size();
        while (r < n) {
            if (r + 1 < n && a.equals(syms.get(r)) && b.equals(syms.get(r + 1))) {
                syms.set(w++, merged);
                r += 2;
            } else {
                syms.set(w++, syms.get(r++));
            }
        }
        if (w < n) {
            syms.subList(w, n).clear();
        }
    }
}
