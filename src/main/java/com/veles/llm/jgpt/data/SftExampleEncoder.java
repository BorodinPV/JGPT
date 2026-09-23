package com.veles.llm.jgpt.data;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Токенизация диалога: лосс только на токенах реплик ассистента (и {@code <eos>} после него).
 */
public final class SftExampleEncoder {

    public static final String USER_PREFIX = "Пользователь: ";
    public static final String ASSISTANT_PREFIX = "Ассистент: ";

    private SftExampleEncoder() {}

    /**
     * {@code JGPT_SFT_CHAT_TEMPLATE} или, если не задан, {@code JGPT_SFT}: оборачивать промпт
     * префиксами {@link #USER_PREFIX}/{@link #ASSISTANT_PREFIX}.
     */
    public static boolean chatTemplateFromEnv() {
        String e = System.getenv("JGPT_SFT_CHAT_TEMPLATE");
        if (e == null || e.isBlank()) {
            e = System.getenv("JGPT_SFT");
        }
        if (e == null || e.isBlank()) {
            return false;
        }
        String t = e.trim();
        return "1".equals(t) || "true".equalsIgnoreCase(t);
    }

    /**
     * Пользовательский текст → шаблон чата. Если строка уже начинается с {@code Пользователь:},
     * при необходимости только дописывается {@link #ASSISTANT_PREFIX}.
     */
    public static String wrapUserChatPrompt(String prompt) {
        if (prompt == null) {
            return null;
        }
        String p = prompt.trim();
        if (p.regionMatches(true, 0, "Пользователь:", 0, "Пользователь:".length())
                || p.regionMatches(true, 0, "пользователь:", 0, "пользователь:".length())) {
            String lower = p.toLowerCase(Locale.ROOT);
            if (!p.contains("Ассистент:") && !lower.contains("ассистент:")) {
                return p + "\n" + ASSISTANT_PREFIX;
            }
            return p;
        }
        return USER_PREFIX + p + "\n" + ASSISTANT_PREFIX;
    }

    public static String applyChatTemplateIfEnabled(String prompt) {
        return applyChatTemplateIfEnabled(null, prompt);
    }

    public static String applyChatTemplateIfEnabled(BPETokenizer tokenizer, String prompt) {
        if (prompt == null || !chatTemplateFromEnv()) {
            return prompt;
        }
        if (tokenizer != null && tokenizer.hasChatRoleTokens()) {
            String p = prompt.trim();
            if (p.startsWith(BPETokenizer.USER_TOKEN)) {
                if (!p.contains(BPETokenizer.ASSISTANT_TOKEN)) {
                    return p + BPETokenizer.ASSISTANT_TOKEN;
                }
                return p;
            }
            return BPETokenizer.USER_TOKEN + p + BPETokenizer.ASSISTANT_TOKEN;
        }
        return wrapUserChatPrompt(prompt);
    }

    public static Encoded encode(BPETokenizer tokenizer, List<SftTurn> turns) {
        if (turns == null || turns.size() < 2) {
            return null;
        }
        boolean roles = tokenizer.hasChatRoleTokens();
        List<Integer> ids = new ArrayList<>();
        List<Boolean> sup = new ArrayList<>();
        ids.add(tokenizer.bosId());
        sup.add(Boolean.FALSE);
        boolean lastAssistant = false;
        for (int t = 0; t < turns.size(); t++) {
            SftTurn turn = turns.get(t);
            boolean assistant = turn.role == SftTurn.Role.ASSISTANT;
            lastAssistant = assistant;
            boolean newline = !roles && t + 1 < turns.size();
            for (int id : turnPiece(tokenizer, turn, assistant, newline)) {
                ids.add(id);
                sup.add(assistant);
            }
        }
        ids.add(tokenizer.eosId());
        sup.add(lastAssistant);
        return toEncoded(ids, sup);
    }

    /**
     * Диалог длиннее {@code maxTokens} режется по границе user-реплики, а не по хвосту токенов.
     * Один ответ, который сам не влезает, повторяет тот же вопрос и заголовок ассистента;
     * {@code <eos>} стоит только на последнем куске.
     */
    public static List<Encoded> encodeFitting(BPETokenizer tokenizer, List<SftTurn> turns, int maxTokens) {
        if (maxTokens < 3) {
            return List.of();
        }
        Encoded full = encode(tokenizer, turns);
        if (full == null) {
            return List.of();
        }
        if (full.tokens.length <= maxTokens) {
            return List.of(full);
        }
        return splitExchanges(tokenizer, groupExchanges(turns), maxTokens);
    }

    /** Роль-токен или префикс «Ассистент:» отдельно от текста, как в {@link #encode}. */
    private static int[] turnPiece(
            BPETokenizer tokenizer, SftTurn turn, boolean assistant, boolean trailingNewline) {
        if (tokenizer.hasChatRoleTokens()) {
            int[] body = tokenizer.encode(turn.content, false, false);
            int[] out = new int[body.length + 1];
            out[0] = assistant ? tokenizer.assistantId() : tokenizer.userId();
            System.arraycopy(body, 0, out, 1, body.length);
            return out;
        }
        String text = (assistant ? ASSISTANT_PREFIX : USER_PREFIX) + turn.content;
        if (trailingNewline) {
            text = text + "\n";
        }
        return tokenizer.encode(text, false);
    }

    /** Пары «user + следующие assistant» до следующего user. */
    private static List<List<SftTurn>> groupExchanges(List<SftTurn> turns) {
        List<List<SftTurn>> exchanges = new ArrayList<>();
        List<SftTurn> cur = null;
        for (SftTurn turn : turns) {
            if (turn.role == SftTurn.Role.USER) {
                if (cur != null && cur.size() >= 2) {
                    exchanges.add(cur);
                }
                cur = new ArrayList<>();
                cur.add(turn);
            } else if (cur != null) {
                cur.add(turn);
            }
        }
        if (cur != null && cur.size() >= 2) {
            exchanges.add(cur);
        }
        return exchanges;
    }

    private static List<Encoded> splitExchanges(
            BPETokenizer tokenizer, List<List<SftTurn>> exchanges, int maxTokens) {
        List<Encoded> out = new ArrayList<>();
        List<SftTurn> buf = new ArrayList<>();
        for (List<SftTurn> ex : exchanges) {
            List<SftTurn> trial = new ArrayList<>(buf.size() + ex.size());
            trial.addAll(buf);
            trial.addAll(ex);
            Encoded together = encode(tokenizer, trial);
            if (together != null && together.tokens.length <= maxTokens) {
                buf = trial;
                continue;
            }
            if (!buf.isEmpty()) {
                Encoded flushed = encode(tokenizer, buf);
                if (flushed != null) {
                    out.add(flushed);
                }
                buf = new ArrayList<>();
            }
            Encoded alone = encode(tokenizer, ex);
            if (alone != null && alone.tokens.length <= maxTokens) {
                buf = new ArrayList<>(ex);
            } else {
                out.addAll(sliceExchange(tokenizer, ex, maxTokens));
            }
        }
        if (!buf.isEmpty()) {
            Encoded flushed = encode(tokenizer, buf);
            if (flushed != null) {
                out.add(flushed);
            }
        }
        return out;
    }

    /** Один обмен не влез: целые реплики assistant, иначе куски одного ответа с тем же user. */
    private static List<Encoded> sliceExchange(BPETokenizer tokenizer, List<SftTurn> ex, int maxTokens) {
        if (ex.size() < 2) {
            return List.of();
        }
        SftTurn user = ex.get(0);
        List<Encoded> out = new ArrayList<>();
        List<SftTurn> pending = new ArrayList<>();
        for (int i = 1; i < ex.size(); i++) {
            SftTurn assistant = ex.get(i);
            List<SftTurn> trial = new ArrayList<>(2 + pending.size());
            trial.add(user);
            trial.addAll(pending);
            trial.add(assistant);
            Encoded together = encode(tokenizer, trial);
            if (together != null && together.tokens.length <= maxTokens) {
                pending.add(assistant);
                continue;
            }
            if (!pending.isEmpty()) {
                Encoded flushed = encode(tokenizer, concat(user, pending));
                if (flushed != null) {
                    out.add(flushed);
                }
                pending = new ArrayList<>();
            }
            Encoded one = encode(tokenizer, List.of(user, assistant));
            if (one != null && one.tokens.length <= maxTokens) {
                pending.add(assistant);
            } else {
                out.addAll(sliceOneAssistant(tokenizer, user, assistant, maxTokens));
            }
        }
        if (!pending.isEmpty()) {
            Encoded flushed = encode(tokenizer, concat(user, pending));
            if (flushed != null) {
                out.add(flushed);
            }
        }
        return out;
    }

    private static List<SftTurn> concat(SftTurn user, List<SftTurn> assistants) {
        List<SftTurn> t = new ArrayList<>(1 + assistants.size());
        t.add(user);
        t.addAll(assistants);
        return t;
    }

    /**
     * Куски одного ответа. Каждый начинается с того же user и заголовка ассистента
     * ({@code <assistant>} или «Ассистент:»), чтобы окно не открывалось серединой ответа.
     */
    private static List<Encoded> sliceOneAssistant(
            BPETokenizer tokenizer, SftTurn user, SftTurn assistant, int maxTokens) {
        boolean roles = tokenizer.hasChatRoleTokens();
        int[] userTok = turnPiece(tokenizer, user, false, !roles);
        int[] asstTok = turnPiece(tokenizer, assistant, true, false);
        int header = assistantHeaderLen(tokenizer, asstTok);
        int content = asstTok.length - header;
        int take = maxTokens - (1 + userTok.length + header) - 1;
        if (take < 1 || content < 1) {
            return List.of();
        }
        List<Encoded> out = new ArrayList<>();
        for (int offset = 0; offset < content; offset += take) {
            int n = Math.min(take, content - offset);
            boolean last = offset + n >= content;
            int[] slice = new int[header + n];
            System.arraycopy(asstTok, 0, slice, 0, header);
            System.arraycopy(asstTok, header + offset, slice, header, n);
            out.add(buildWindow(tokenizer, userTok, slice, last));
        }
        return out;
    }

    private static int assistantHeaderLen(BPETokenizer tokenizer, int[] asstTurnTokens) {
        if (tokenizer.hasChatRoleTokens()) {
            return asstTurnTokens.length > 0 && asstTurnTokens[0] == tokenizer.assistantId() ? 1 : 0;
        }
        int[] prefix = tokenizer.encode(ASSISTANT_PREFIX, false);
        if (prefix.length > 0 && prefix.length <= asstTurnTokens.length) {
            for (int i = 0; i < prefix.length; i++) {
                if (asstTurnTokens[i] != prefix[i]) {
                    return 0;
                }
            }
            return prefix.length;
        }
        return 0;
    }

    private static Encoded buildWindow(BPETokenizer tokenizer, int[] userTok, int[] asstSlice, boolean eos) {
        int n = 1 + userTok.length + asstSlice.length + (eos ? 1 : 0);
        int[] tokens = new int[n];
        boolean[] supervised = new boolean[n];
        int p = 0;
        tokens[p] = tokenizer.bosId();
        p++;
        for (int id : userTok) {
            tokens[p++] = id;
        }
        for (int id : asstSlice) {
            tokens[p] = id;
            supervised[p] = true;
            p++;
        }
        if (eos) {
            tokens[p] = tokenizer.eosId();
            supervised[p] = true;
        }
        return new Encoded(tokens, supervised);
    }

    private static Encoded toEncoded(List<Integer> ids, List<Boolean> sup) {
        if (ids.size() < 3) {
            return null;
        }
        boolean any = false;
        for (Boolean b : sup) {
            if (b) {
                any = true;
                break;
            }
        }
        if (!any) {
            return null;
        }
        int[] tokens = new int[ids.size()];
        boolean[] supervised = new boolean[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            tokens[i] = ids.get(i);
            supervised[i] = sup.get(i);
        }
        return new Encoded(tokens, supervised);
    }

    public static final class Encoded {
        public final int[] tokens;
        public final boolean[] supervised;

        Encoded(int[] tokens, boolean[] supervised) {
            this.tokens = tokens;
            this.supervised = supervised;
        }
    }
}
