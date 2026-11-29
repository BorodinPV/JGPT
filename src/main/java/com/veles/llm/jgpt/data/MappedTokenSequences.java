package com.veles.llm.jgpt.data;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.AbstractList;
import java.util.Random;
import java.util.RandomAccess;

/** Read-only token storage. Only the window permutation lives on heap. */
final class MappedTokenSequences extends AbstractList<int[]> implements RandomAccess, AutoCloseable {
    private static final ValueLayout.OfChar CHAR = ValueLayout.JAVA_CHAR_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);
    private static final ValueLayout.OfInt INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);
    private final Path path;
    private boolean closed;
    private final Arena arena = Arena.ofShared();
    private final MemorySegment tokens;
    private final int[] order;
    private final int seqLen;
    private final int width;

    MappedTokenSequences(Path path, int seqLen, int width) throws IOException {
        this(path, seqLen, width, null);
    }

    private MappedTokenSequences(Path path, int seqLen, int width, int[] selected) throws IOException {
        this.path = path;
        if (seqLen <= 0 || (width != 2 && width != 4)) throw new IllegalArgumentException("Invalid token layout");
        this.seqLen = seqLen;
        this.width = width;
        try (var channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = channel.size();
            if (size % width != 0) throw new IOException("Truncated token file: " + path);
            long count = size / width;
            int windows = Math.toIntExact(Math.max(0, (count - 1) / seqLen));
            order = selected == null ? new int[windows] : selected;
            if (selected == null) {
                for (int i = 0; i < order.length; i++) order[i] = i;
            }
            tokens = size == 0 ? MemorySegment.NULL : channel.map(FileChannel.MapMode.READ_ONLY, 0, size, arena);
        } catch (IOException | RuntimeException | Error e) {
            arena.close();
            throw e;
        }
    }

    @Override
    public int size() { return order.length; }

    @Override
    public int[] get(int index) {
        java.util.Objects.checkIndex(index, order.length);
        int[] window = new int[seqLen + 1];
        long offset = (long) order[index] * seqLen * width;
        for (int i = 0; i < window.length; i++) {
            window[i] = width == 2 ? tokens.get(CHAR, offset) : tokens.get(INT, offset);
            offset += width;
        }
        return window;
    }

    void shuffle(Random random) {
        for (int i = order.length; i > 1; i--) {
            int j = random.nextInt(i);
            int value = order[i - 1];
            order[i - 1] = order[j];
            order[j] = value;
        }
    }

    MappedTokenSequences slice(int from, int to) throws IOException {
        return new MappedTokenSequences(path, seqLen, width, java.util.Arrays.copyOfRange(order, from, to));
    }

    @Override
    public void close() {
        if (!closed) {
            arena.close();
            closed = true;
        }
    }
}
