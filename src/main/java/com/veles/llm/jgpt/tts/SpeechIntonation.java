package com.veles.llm.jgpt.tts;

/** Punctuation and pacing controls shared by the GUI and CLI. */
public enum SpeechIntonation {
    NEUTRAL("Нейтральная", "", 1.0),
    QUESTION("Вопросительная", "?", 1.0),
    EXCLAMATION("Восклицательная", "!", 1.0),
    CALM("Спокойная", ".", 1.12);

    private final String label;
    private final String ending;
    private final double pace;

    SpeechIntonation(String label, String ending, double pace) {
        this.label = label;
        this.ending = ending;
        this.pace = pace;
    }

    String applyTo(String text) {
        if (ending.isEmpty() || text.isBlank()) return text;
        return text.stripTrailing().replaceFirst("[.!?…]+$", "") + ending;
    }

    void adjustDurations(int[] spans) {
        if (pace == 1.0) return;
        for (int i = 0; i < spans.length; i++) {
            spans[i] = (int) Math.round(spans[i] * pace);
        }
    }

    @Override
    public String toString() {
        return label;
    }
}
