import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.model.GPTModel;
import com.veles.llm.jgpt.model.KvCacheGpu;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.stream.IntStream;

/** Experimental greedy decoder for the RUSLAN 16-codebook checkpoint. */
public class GenerateAudioCodes {
    private static final int BOOKS = 16;
    private static final int OFFSET = 0xE000;
    private static final int CODEBOOK_SIZE = 2048;
    private static final int CONTEXT = 1536;

    public static void main(String[] args) throws Exception {
        if (args.length != 5 && args.length != 6) {
            throw new IllegalArgumentException("Expected weights, tokenizer, prompts, output directory, max codes");
        }
        var tokenizer = BPETokenizer.load(args[1]);
        boolean raw = args.length == 6 && args[5].equals("--raw-codes");
        int textVocab = tokenizer.getVocabSize();
        int vocab = textVocab + (raw ? CODEBOOK_SIZE : 0);
        int[] codes = new int[vocab];
        for (int id = 0; id < vocab; id++) {
            if (raw) {
                codes[id] = id - textVocab;
                continue;
            }
            String symbol = tokenizer.decode(new int[] {id}).strip();
            codes[id] = symbol.length() == 1 ? symbol.charAt(0) - OFFSET : -1;
        }
        int[] candidates = IntStream.range(0, vocab)
                .filter(id -> codes[id] >= 0 && codes[id] < CODEBOOK_SIZE)
                .toArray();
        if (candidates.length == 0) {
            throw new IllegalStateException("Checkpoint tokenizer has no audio codes");
        }
        System.out.printf("Audio IDs: %d / %d%n", candidates.length, vocab);
        var model = new GPTModel(vocab, CONTEXT, 128, 4, 2, 512, true);
        model.loadWeights(args[0]);
        Path out = Path.of(args[3]);
        Files.createDirectories(out);
        int requested = Integer.parseInt(args[4]);
        if (requested < BOOKS) {
            throw new IllegalArgumentException("Maximum must allow at least one frame");
        }
        int index = 0;
        for (String line : Files.readAllLines(Path.of(args[2]))) {
            String prompt = line.strip();
            if (prompt.isEmpty()) continue;
            int[] prefix = tokenizer.encodePrompt("<user>" + prompt + "<assistant>");
            int budget = Math.min(requested, CONTEXT - prefix.length) / BOOKS * BOOKS;
            if (budget < BOOKS) throw new IllegalArgumentException("Prompt exceeds available context");
            var generated = new ArrayList<Integer>();
            try (var cache = new KvCacheGpu(2, 4, 32, CONTEXT)) {
                Tensor input = new Tensor(new int[] {1, prefix.length});
                for (int i = 0; i < prefix.length; i++) input.internalBuffer()[i] = prefix[i];
                float[] logits = model.forwardPrefill(input, cache, 0).internalBuffer();
                int offset = logits.length - vocab;
                Tensor nextInput = new Tensor(new int[] {1, 1});
                for (int i = 0; i < budget; i++) {
                    int best = -1;
                    float score = Float.NEGATIVE_INFINITY;
                    if (i > 0 && i % BOOKS == 0) {
                        best = tokenizer.eosId();
                        score = logits[offset + best];
                    }
                    for (int id : candidates) {
                        float value = logits[offset + id];
                        if (value > score) {
                            best = id;
                            score = value;
                        }
                    }
                    if (best < 0 || !Float.isFinite(score)) {
                        throw new IllegalStateException("No finite audio prediction");
                    }
                    if (best == tokenizer.eosId()) break;
                    generated.add(codes[best]);
                    if (i + 1 == budget) break;
                    nextInput.internalBuffer()[0] = best;
                    int position = prefix.length + i;
                    logits = model.forwardDecode(nextInput, cache, position, position).internalBuffer();
                    offset = logits.length - vocab;
                }
            }
            Files.writeString(out.resolve(String.format("%02d.json", index++)), generated.toString() + "\n");
            System.out.printf("%d codes: %s%n", generated.size(), prompt);
        }
    }
}
