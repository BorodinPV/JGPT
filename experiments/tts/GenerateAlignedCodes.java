import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.model.GPTModel;
import com.veles.llm.jgpt.model.KvCacheGpu;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;

public class GenerateAlignedCodes {
    private static final int CONTEXT = 1536;
    private static final int CODES = 2048;

    public static void main(String[] args) throws Exception {
        var tokenizer = BPETokenizer.load(args[1]);
        int textVocab = tokenizer.getVocabSize();
        int vocab = textVocab + CODES;
        var model = new GPTModel(vocab, CONTEXT, 128, 4, 2, 512, true);
        model.loadWeights(args[0]);
        Path output = Files.createDirectories(Path.of(args[3]));
        boolean useHints = Boolean.parseBoolean(args[4]);
        int index = 0;
        for (String line : Files.readAllLines(Path.of(args[2]))) {
            String[] fields = line.split("\t", 3);
            int[] prefix = tokenizer.encodePrompt("<user>" + fields[0] + "<assistant>");
            String[] segments = useHints ? fields[2].split(" ") : new String[] {":" + fields[1]};
            var generated = new ArrayList<Integer>();
            try (var cache = new KvCacheGpu(2, 4, 32, CONTEXT)) {
                Tensor input = new Tensor(new int[] {1, prefix.length});
                for (int i = 0; i < prefix.length; i++) input.internalBuffer()[i] = prefix[i];
                float[] logits = model.forwardPrefill(input, cache, 0).internalBuffer();
                Tensor next = new Tensor(new int[] {1, 1});
                int position = prefix.length;
                for (String segment : segments) {
                    int mark = segment.lastIndexOf(':');
                    int frames = Integer.parseInt(segment.substring(mark + 1));
                    if (useHints) {
                        String cue = "<user>" + segment.substring(0, mark) + "<assistant>";
                        for (int id : tokenizer.encode(cue, false, false)) {
                            logits = advance(model, cache, next, id, position++);
                        }
                    }
                    for (int i = 0; i < frames * 16; i++) {
                        int offset = logits.length - vocab;
                        int best = textVocab;
                        for (int id = textVocab + 1; id < vocab; id++) {
                            if (logits[offset + id] > logits[offset + best]) best = id;
                        }
                        generated.add(best - textVocab);
                        logits = advance(model, cache, next, best, position++);
                    }
                }
            }
            Files.writeString(output.resolve(String.format("%02d.json", index++)), generated.toString() + "\n");
            System.out.printf("%d codes: %s%n", generated.size(), fields[0]);
        }
    }

    private static float[] advance(GPTModel model, KvCacheGpu cache, Tensor input, int id, int position) {
        if (position >= CONTEXT) throw new IllegalArgumentException("Schedule exceeds context");
        input.internalBuffer()[0] = id;
        return model.forwardDecode(input, cache, position, position).internalBuffer();
    }
}
