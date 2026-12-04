import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;
import com.veles.llm.jgpt.training.LLMConfig;
import com.veles.llm.jgpt.training.LLMTrainer;
import com.veles.llm.jgpt.training.TrainingStopFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class TrainRawAudioCodes {
    private static final int BOOKS = 16;
    private static final int CODES = 2048;
    private static final int CONTEXT = 1536;

    private record Example(String text, int[] codes, String[] schedule) {}

    private static List<Example> read(Path file) throws Exception {
        var rows = new ArrayList<Example>();
        for (String line : Files.readAllLines(file)) {
            String[] fields = line.split("\t", -1);
            if ((fields.length != 2 && fields.length != 3) || fields[0].isBlank()) {
                throw new IllegalArgumentException("Expected text and codes in " + file);
            }
            int[] codes = Arrays.stream(fields[1].split(" ")).mapToInt(Integer::parseInt).toArray();
            if (codes.length == 0 || codes.length % BOOKS != 0
                    || Arrays.stream(codes).anyMatch(code -> code < 0 || code >= CODES)) {
                throw new IllegalArgumentException("Invalid audio frame in " + file);
            }
            rows.add(new Example(fields[0], codes, fields.length == 3 ? fields[2].split(" ") : new String[0]));
        }
        return rows;
    }

    private static DataLoader loader(List<Example> rows, BPETokenizer tokenizer) {
        var loader = new DataLoader(tokenizer, CONTEXT, 2);
        for (Example row : rows) {
            int[] prefix = tokenizer.encodePrompt("<user>" + row.text() + "<assistant>");
            int[] tokens = new int[CONTEXT + 1];
            int[] targets = new int[CONTEXT];
            Arrays.fill(tokens, tokenizer.padId());
            Arrays.fill(targets, -1);
            System.arraycopy(prefix, 0, tokens, 0, prefix.length);
            int position = prefix.length;
            int audioIndex = 0;
            String[] schedule = row.schedule();
            if (schedule.length == 0) {
                for (int code : row.codes()) {
                    int id = tokenizer.getVocabSize() + code;
                    tokens[position] = id;
                    targets[position++ - 1] = id;
                }
            } else {
                for (String segment : schedule) {
                    int mark = segment.lastIndexOf(':');
                    int frames = Integer.parseInt(segment.substring(mark + 1));
                    String cue = "<user>" + segment.substring(0, mark) + "<assistant>";
                    int[] hint = tokenizer.encode(cue, false, false);
                    System.arraycopy(hint, 0, tokens, position, hint.length);
                    position += hint.length;
                    for (int i = 0; i < frames * BOOKS; i++) {
                        int id = tokenizer.getVocabSize() + row.codes()[audioIndex++];
                        tokens[position] = id;
                        targets[position++ - 1] = id;
                    }
                }
                if (audioIndex != row.codes().length) {
                    throw new IllegalArgumentException("Schedule does not cover all audio codes");
                }
            }
            if (position > CONTEXT) throw new IllegalArgumentException("Example exceeds context");
            tokens[position] = tokenizer.eosId();
            targets[position - 1] = tokenizer.eosId();
            loader.loadSftWindow(tokens, targets);
        }
        return loader;
    }

    public static void main(String[] args) throws Exception {
        int epochs = Integer.parseInt(args[0]);
        var train = read(Path.of("train.tsv"));
        var heldout = read(Path.of("holdout.tsv"));
        var tokenizerTexts = new ArrayList<>(train.stream().map(Example::text).toList());
        if (Files.isRegularFile(Path.of("cue_vocab.txt"))) {
            tokenizerTexts.addAll(Files.readAllLines(Path.of("cue_vocab.txt")));
        }
        var tokenizer = BPETokenizer.train(tokenizerTexts, 4096, false);
        tokenizer.save("tokenizer.bin");
        int vocab = tokenizer.getVocabSize() + CODES;
        var cfg = new LLMConfig("ruslan-raw", vocab, CONTEXT, 128, 4, 2, 512, 2, 1, 0.001f, epochs);
        var model = new GPTModel(vocab, CONTEXT, 128, 4, 2, 512, true);
        var trainer = new LLMTrainer(model, cfg.toTrainingConfig("checkpoints/audio-raw", vocab),
                loader(train, tokenizer), loader(heldout, tokenizer));
        System.out.printf("Raw TTS: %d train / %d holdout, text vocab=%d, audio vocab=%d%n",
                train.size(), heldout.size(), tokenizer.getVocabSize(), CODES);
        TrainingStopFile.installOsInterrupt(trainer::requestSupervisedStop);
        trainer.train();
        trainer.saveCheckpoint("final");
    }
}
