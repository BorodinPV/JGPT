package com.veles.llm.jgpt.training;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Манифест поколения чекпоинта ({@code manifest.json}). Публикуется последним — после записи и fsync всех файлов
 * поколения. Resume считает поколение согласованным только если манифест существует и размеры/контрольные суммы
 * всех файлов совпадают. Формат файлов внутри поколения не меняется (checkpoint v5, веса MODEL_WEIGHTS_FORMAT_V1).
 */
final class GenerationManifest {

    static final int FORMAT = 1;

    final String name;
    final int globalStep;
    final int epochIndex;
    final int seqIndex;
    final float bestLoss;
    final long createdMs;
    final Map<String, FileEntry> files;
    /** Описание eval, которым получен bestLoss (шаг 3): режим/размер выборки и идентичность validation. */
    final String evalSampling;
    final String evalValIdentity;

    GenerationManifest(
            String name,
            int globalStep,
            int epochIndex,
            int seqIndex,
            float bestLoss,
            long createdMs,
            Map<String, FileEntry> files) {
        this(name, globalStep, epochIndex, seqIndex, bestLoss, createdMs, files, null, null);
    }

    GenerationManifest(
            String name,
            int globalStep,
            int epochIndex,
            int seqIndex,
            float bestLoss,
            long createdMs,
            Map<String, FileEntry> files,
            String evalSampling,
            String evalValIdentity) {
        this.name = name;
        this.globalStep = globalStep;
        this.epochIndex = epochIndex;
        this.seqIndex = seqIndex;
        this.bestLoss = bestLoss;
        this.createdMs = createdMs;
        this.files = Map.copyOf(files);
        this.evalSampling = evalSampling;
        this.evalValIdentity = evalValIdentity;
    }

    record FileEntry(long size, String sha256) {}

    static GenerationManifest read(Path file) throws IOException {
        String text = Files.readString(file, StandardCharsets.UTF_8);
        Object root = new Json(text).parse();
        if (!(root instanceof Map<?, ?> obj)) {
            throw new IOException("manifest: ожидался JSON-объект: " + file);
        }
        long format = asLong(obj.get("format"), "format");
        if (format != FORMAT) {
            throw new IOException("manifest: неподдерживаемый формат " + format + ": " + file);
        }
        String name = asString(obj.get("name"), "name");
        int globalStep = (int) asLong(obj.get("globalStep"), "globalStep");
        int epochIndex = (int) asLong(obj.get("epochIndex"), "epochIndex");
        int seqIndex = (int) asLong(obj.get("seqIndex"), "seqIndex");
        float bestLoss = (float) asDouble(obj.get("bestLoss"), "bestLoss");
        long createdMs = asLong(obj.get("createdMs"), "createdMs");
        Object filesObj = obj.get("files");
        if (!(filesObj instanceof Map<?, ?> fm)) {
            throw new IOException("manifest: нет объекта files: " + file);
        }
        Map<String, FileEntry> files = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : fm.entrySet()) {
            String fname = String.valueOf(e.getKey());
            if (!(e.getValue() instanceof Map<?, ?> fe)) {
                throw new IOException("manifest: запись files." + fname + " не объект");
            }
            long size = asLong(fe.get("size"), "files." + fname + ".size");
            String sha = asString(fe.get("sha256"), "files." + fname + ".sha256");
            files.put(fname, new FileEntry(size, sha));
        }
        if (files.isEmpty()) {
            throw new IOException("manifest: пустой files: " + file);
        }
        String evalSampling = asStringOpt(obj.get("evalSampling"));
        String evalValIdentity = asStringOpt(obj.get("evalValIdentity"));
        return new GenerationManifest(
                name, globalStep, epochIndex, seqIndex, bestLoss, createdMs, files, evalSampling, evalValIdentity);
    }

    private static String asStringOpt(Object o) {
        return o instanceof String s ? s : null;
    }

    String toJson() {
        StringBuilder sb = new StringBuilder(512);
        sb.append("{\n");
        sb.append("  \"format\": ").append(FORMAT).append(",\n");
        sb.append("  \"name\": ").append(quote(name)).append(",\n");
        sb.append("  \"globalStep\": ").append(globalStep).append(",\n");
        sb.append("  \"epochIndex\": ").append(epochIndex).append(",\n");
        sb.append("  \"seqIndex\": ").append(seqIndex).append(",\n");
        sb.append("  \"bestLoss\": ").append(bestLoss).append(",\n");
        sb.append("  \"createdMs\": ").append(createdMs).append(",\n");
        if (evalSampling != null) {
            sb.append("  \"evalSampling\": ").append(quote(evalSampling)).append(",\n");
        }
        if (evalValIdentity != null) {
            sb.append("  \"evalValIdentity\": ").append(quote(evalValIdentity)).append(",\n");
        }
        sb.append("  \"files\": {\n");
        int i = 0;
        for (Map.Entry<String, FileEntry> e : files.entrySet()) {
            sb.append("    ").append(quote(e.getKey())).append(": {\"size\": ")
                    .append(e.getValue().size()).append(", \"sha256\": ")
                    .append(quote(e.getValue().sha256())).append('}');
            if (++i < files.size()) {
                sb.append(',');
            }
            sb.append('\n');
        }
        sb.append("  }\n}\n");
        return sb.toString();
    }

    private static long asLong(Object o, String field) throws IOException {
        if (o instanceof Long l) {
            return l;
        }
        if (o instanceof Double d) {
            return d.longValue();
        }
        throw new IOException("manifest: поле " + field + " не число: " + o);
    }

    private static double asDouble(Object o, String field) throws IOException {
        if (o instanceof Double d) {
            return d;
        }
        if (o instanceof Long l) {
            return l.doubleValue();
        }
        throw new IOException("manifest: поле " + field + " не число: " + o);
    }

    private static String asString(Object o, String field) throws IOException {
        if (o instanceof String s) {
            return s;
        }
        throw new IOException("manifest: поле " + field + " не строка: " + o);
    }

    private static String quote(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
        return sb.toString();
    }

    /** Минимальный JSON-парсер под фиксированную схему манифеста (объекты, строки, числа). */
    private static final class Json {
        private final String s;
        private int pos;

        Json(String s) {
            this.s = s;
        }

        Object parse() throws IOException {
            Object v = parseValue();
            skipWs();
            if (pos != s.length()) {
                throw new IOException("manifest: лишние символы после JSON (pos=" + pos + ")");
            }
            return v;
        }

        private Object parseValue() throws IOException {
            skipWs();
            if (pos >= s.length()) {
                throw new IOException("manifest: неожиданный конец JSON");
            }
            char c = s.charAt(pos);
            return switch (c) {
                case '{' -> parseObject();
                case '"' -> parseString();
                default -> {
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        yield parseNumber();
                    }
                    throw new IOException("manifest: неожиданный символ '" + c + "' (pos=" + pos + ")");
                }
            };
        }

        private Map<String, Object> parseObject() throws IOException {
            expect('{');
            Map<String, Object> out = new LinkedHashMap<>();
            skipWs();
            if (peek() == '}') {
                pos++;
                return out;
            }
            while (true) {
                skipWs();
                String key = parseString();
                skipWs();
                expect(':');
                Object value = parseValue();
                out.put(key, value);
                skipWs();
                char c = next();
                if (c == '}') {
                    return out;
                }
                if (c != ',') {
                    throw new IOException("manifest: ожидалась ',' или '}' (pos=" + (pos - 1) + ")");
                }
            }
        }

        private String parseString() throws IOException {
            expect('"');
            StringBuilder sb = new StringBuilder();
            while (true) {
                char c = next();
                if (c == '"') {
                    return sb.toString();
                }
                if (c == '\\') {
                    char e = next();
                    switch (e) {
                        case '"' -> sb.append('"');
                        case '\\' -> sb.append('\\');
                        case '/' -> sb.append('/');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'u' -> {
                            if (pos + 4 > s.length()) {
                                throw new IOException("manifest: обрезанный \\u escape");
                            }
                            String hex = s.substring(pos, pos + 4);
                            pos += 4;
                            sb.append((char) Integer.parseInt(hex, 16));
                        }
                        default -> throw new IOException("manifest: неизвестный escape \\" + e);
                    }
                } else {
                    sb.append(c);
                }
            }
        }

        private Object parseNumber() throws IOException {
            int start = pos;
            if (peek() == '-') {
                pos++;
            }
            boolean floating = false;
            while (pos < s.length()) {
                char c = s.charAt(pos);
                if (c >= '0' && c <= '9') {
                    pos++;
                } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                    floating = floating || c == '.' || c == 'e' || c == 'E';
                    pos++;
                } else {
                    break;
                }
            }
            String num = s.substring(start, pos);
            try {
                if (floating) {
                    return Double.parseDouble(num);
                }
                return Long.parseLong(num);
            } catch (NumberFormatException e) {
                throw new IOException("manifest: некорректное число " + num, e);
            }
        }

        private void skipWs() {
            while (pos < s.length() && Character.isWhitespace(s.charAt(pos))) {
                pos++;
            }
        }

        private char peek() throws IOException {
            if (pos >= s.length()) {
                throw new IOException("manifest: неожиданный конец JSON");
            }
            return s.charAt(pos);
        }

        private char next() throws IOException {
            char c = peek();
            pos++;
            return c;
        }

        private void expect(char c) throws IOException {
            char got = next();
            if (got != c) {
                throw new IOException("manifest: ожидался '" + c + "', получен '" + got + "' (pos=" + (pos - 1) + ")");
            }
        }
    }
}
