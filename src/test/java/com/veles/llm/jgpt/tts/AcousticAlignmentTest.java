package com.veles.llm.jgpt.tts;

import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class AcousticAlignmentTest {
    @Test
    void keepsBothRecordingFramesOfExpandedFinalPhoneme() {
        float[] a = frame(1);
        float[] b = frame(2);
        var alignment = AcousticAlignment.transfer(new float[][]{a, b}, new int[]{1, 1},
                new float[][]{a, b, b});
        assertArrayEquals(new int[]{1, 2}, alignment.durations());
    }

    @Test
    void keepsBothRecordingFramesOfExpandedMiddlePhoneme() {
        float[] a = frame(1);
        float[] b = frame(2);
        float[] c = frame(3);
        var alignment = AcousticAlignment.transfer(new float[][]{a, b, c}, new int[]{1, 1, 1},
                new float[][]{a, b, b, c});
        assertArrayEquals(new int[]{1, 2, 1}, alignment.durations());
    }

    @Test
    void keepsBoundaryWhenTwoReferenceFramesShareOneRecordingFrame() {
        float[] a = frame(1);
        float[] b = frame(2);
        var alignment = AcousticAlignment.transfer(new float[][]{a, b, b}, new int[]{1, 2},
                new float[][]{a, b});
        assertArrayEquals(new int[]{1, 1}, alignment.durations());
    }

    @Test
    void preservesDurationsOnDiagonalPath() {
        float[][] mel = {frame(1), frame(2), frame(3), frame(4)};
        var alignment = AcousticAlignment.transfer(mel, new int[]{1, 2, 1}, mel);
        assertArrayEquals(new int[]{1, 2, 1}, alignment.durations());
    }

    @Test
    void detectsLevelOnlyTransitionWithDifferentRecordingGain() {
        float low = -2.2126973f;
        float high = -2.2898583f;
        float gain = -.44850397f;
        float[][] reference = levelStep(low, high, 5);
        float[][] recording = levelStep(low + gain, high + gain, 7);
        var alignment = AcousticAlignment.transfer(reference, new int[]{5, 7}, recording);
        assertArrayEquals(new int[]{7, 5}, alignment.durations());
    }

    private static float[][] levelStep(float low, float high, int edge) {
        float[][] mel = new float[12][80];
        for (int i = 0; i < mel.length; i++) Arrays.fill(mel[i], i < edge ? low : high);
        return mel;
    }

    private static float[] frame(int component) {
        float[] mel = new float[80];
        for (int bin = 0; bin < mel.length; bin++) {
            mel[bin] = (float) Math.cos(Math.PI * component * (bin + .5) / mel.length);
        }
        return mel;
    }
}
