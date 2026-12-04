package com.veles.llm.jgpt.tts;

import com.veles.llm.jgpt.data.SftJson;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAGIC;

/** Self-contained Java text-to-speech experiment with no pretrained dependencies. */
public final class ScratchSpeech {
    private static final String ALPHABET = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя,;:.!?";
    private static final int FEATURES = 16;
    private static final int BINS = 80;

    private ScratchSpeech() {}

    private record Row(String text, Path wav) {}
    private record Example(int[] ids, float[][] mel) {}

    public static void main(String[] args) throws IOException {
        if (args.length < 1) throw new IllegalArgumentException("Expected manifest, prepare, train or speak");
        switch (args[0]) {
            case "manifest" -> {
                if (args.length != 5) throw new IllegalArgumentException("manifest WAV_DIR METADATA TRAIN HOLDOUT");
                manifests(Path.of(args[1]), Path.of(args[2]), Path.of(args[3]), Path.of(args[4]));
            }
            case "prepare" -> {
                if (args.length != 5 && args.length != 6)
                    throw new IllegalArgumentException("prepare TRAIN HOLDOUT RUN_DIR WIDTH [WORKERS]");
                prepare(Path.of(args[1]), Path.of(args[2]), Path.of(args[3]), Integer.parseInt(args[4]),
                        args.length == 6 ? Integer.parseInt(args[5]) : 1);
            }
            case "aligned-shape" -> {
                if (args.length != 4) throw new IllegalArgumentException("aligned-shape FRONTEND_DIR RUN_DIR WIDTH");
                Path alphabet = Path.of(args[1]).resolve("java-frontend/acoustic-symbols.tsv");
                int vocabulary;
                try (var rows = Files.lines(alphabet)) {
                    vocabulary = rows.mapToInt(row -> Integer.parseInt(row.split("\t", -1)[1]))
                            .max().orElseThrow() + 1;
                }
                pathHeader(Path.of(args[2]).resolve("shape.bin"), Integer.parseInt(args[3]), vocabulary);
            }
            case "speak-aligned" -> {
                if (args.length != 5)
                    throw new IllegalArgumentException("speak-aligned RUN_DIR FRONTEND_DIR OUTPUT.wav TEXT");
                speakAligned(Path.of(args[1]), Path.of(args[2]), Path.of(args[3]), args[4]);
            }
            case "train" -> {
                if (args.length != 4) throw new IllegalArgumentException("train RUN_DIR EPOCHS LEARNING_RATE");
                train(Path.of(args[1]),Integer.parseInt(args[2]),Float.parseFloat(args[3]));
            }
            case "speak" -> {
                if (args.length != 4 && args.length != 5)
                    throw new IllegalArgumentException("speak RUN_DIR OUTPUT.wav TEXT [HIFIGAN.onnx]");
                speak(Path.of(args[1]), Path.of(args[2]), args[3], args.length == 5 ? Path.of(args[4]) : null);
            }
            default -> throw new IllegalArgumentException("Unknown command " + args[0]);
        }
    }

    private static void manifests(Path directory, Path metadata, Path train, Path held) throws IOException {
        Map<String,Path> wavs=new HashMap<>();
        try (var files=Files.walk(directory.toAbsolutePath())) {
            for (Path path : files.filter(Files::isRegularFile).filter(p -> p.toString().endsWith(".wav")).toList()) {
                String name=path.getFileName().toString();
                if (wavs.put(name.substring(0,name.length()-4),path)!=null) throw new IOException("Duplicate WAV " + name);
            }
        }
        Set<String> seen=new HashSet<>();
        List<Row> corpus=new ArrayList<>();
        for (String line:Files.readAllLines(metadata)) {
            String[] parts=line.replaceFirst("^\ufeff","").split("\\|",2);
            if (parts.length!=2) continue;
            String name=parts[0].strip().replaceFirst("\\.wav$","");
            Path wav=wavs.get(name);
            if (wav==null) continue;
            String text=parts[1].strip();
            String key=normalized(text);
            if (!key.isBlank() && seen.add(key)) corpus.add(new Row(text,wav));
        }
        if (corpus.size()<2) throw new IOException("No matching Ruslan audio and metadata");
        Collections.shuffle(corpus,new Random(730));
        int n=Math.min(300,Math.max(1,corpus.size()/50));
        writeManifest(held,corpus.subList(0,n));
        writeManifest(train,corpus.subList(n,corpus.size()));
        System.out.printf("Manifest: %d train, %d held-out%n",corpus.size()-n,n);
    }

    private static void writeManifest(Path path,List<Row> rows) throws IOException {
        try(var out=Files.newBufferedWriter(path,StandardOpenOption.CREATE_NEW)) {
            for(Row r:rows) {
                out.write("{\"text\":" + quoted(r.text) + ",\"wav\":" + quoted(r.wav.toString()) + "}");
                out.newLine();
            }
        }
    }

    private static String quoted(String value) {
        var out = new StringBuilder("\"");
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c == '"' || c == '\\') out.append('\\').append(c);
            else if (c < 32) out.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
            else out.append(c);
        }
        return out.append('"').toString();
    }

    private static String normalized(String text) {
        text=java.text.Normalizer.normalize(text.toLowerCase(Locale.ROOT),java.text.Normalizer.Form.NFC);
        var out=new StringBuilder(text.length());
        for (int i=0;i<text.length();i++) {
            char c=text.charAt(i);
            if (ALPHABET.indexOf(c)>=0) out.append(c);
            else if (Character.isWhitespace(c)) out.append(' ');
        }
        return out.toString().strip().replaceAll(" +"," ");
    }

    private static int[] symbols(String text) {
        return normalized(text).chars().map(c -> ALPHABET.indexOf(c)+1).toArray();
    }

    private static List<Row> rows(Path path) throws IOException {
        Path parent=path.toAbsolutePath().getParent();
        List<Row> result=new ArrayList<>();
        for (String line:Files.readAllLines(path)) {
            if(line.isBlank())continue;
            if (!(SftJson.parseDocument(line) instanceof Map<?,?> row)
                || !(row.get("text") instanceof String text) || !(row.get("wav") instanceof String wav)) {
                throw new IOException("Expected text and wav in " + path);
            }
            result.add(new Row(text,parent.resolve(wav)));
        }
        return result;
    }

    private static void prepare(Path train,Path holdout,Path run,int width,int workers) throws IOException {
        if(width!=256&&width!=512)throw new IllegalArgumentException("Width must be 256 or 512");
        if (workers < 1 || workers > 64) throw new IllegalArgumentException("Workers must be between 1 and 64");
        System.out.printf("Preparation workers: %d%n", workers);
        List<Row> training=rows(train);
        List<Row> validation=rows(holdout);
        Set<Path> trainWav=new HashSet<>();
        Set<String> trainText=new HashSet<>();
        for(Row row:training) {
            trainWav.add(row.wav.toRealPath());
            trainText.add(normalized(row.text));
        }
        for(Row row:validation) {
            if(trainWav.contains(row.wav.toRealPath()) || trainText.contains(normalized(row.text))) {
                throw new IOException("Train/holdout overlap: "+row.wav);
            }
        }
        Path raw=run.resolve("raw.tmp");
        double[][] prototypes=new double[ALPHABET.length()+1][FEATURES];
        long[] counts=new long[prototypes.length];
        int accepted=0;
        try (var pool = Executors.newFixedThreadPool(workers)) {
            try(var cache=output(raw)) {
                var pending = new ArrayDeque<Future<Example>>();
                int submitted = 0;
                for(int index=0;index<training.size();index++) {
                    while (submitted < training.size() && pending.size() < workers * 2) {
                        Row row = training.get(submitted++);
                        pending.add(pool.submit(() -> load(row)));
                    }
                    Example x = result(pending.remove());
                    if(x!=null) {
                        accepted++;
                        int[] spans=initial(x.ids,x.mel.length);
                        var features=features(x.mel);
                        int frame=0;
                        for(int j=0;j<x.ids.length;j++) {
                            int id=x.ids[j];
                            for(int k=0;k<spans[j];k++,frame++) {
                                for(int f=0;f<FEATURES;f++) prototypes[id][f]+=features[frame][f];
                                counts[id]++;
                            }
                        }
                        write(cache,x,spans);
                    }
                    if((index+1)%100==0) System.out.printf("Analyze train: %d/%d, accepted %d%n",index+1,training.size(),accepted);
                }
            }
            if(accepted==0)throw new IOException("No usable train recordings");
            for(int id=0;id<counts.length;id++) if(counts[id]>0) {
                for(int f=0;f<FEATURES;f++)prototypes[id][f]/=counts[id];
            }
            double[] logSum=new double[counts.length];
            long[] symbols=new long[counts.length];
            pathHeader(run.resolve("shape.bin"), width, ALPHABET.length() + 1);
            long frames=0;
            try(var cache=input(raw); var data=output(run.resolve("train.bin"))) {
                data.writeInt(MAGIC); data.writeInt(accepted);
                var pending = new ArrayDeque<Future<Sample>>();
                int submitted = 0;
                for(int i=0;i<accepted;i++) {
                    while (submitted < accepted && pending.size() < workers * 2) {
                        Example example = read(cache);
                        pending.add(pool.submit(() -> new Sample(example, align(example, prototypes))));
                        submitted++;
                    }
                    Sample aligned = result(pending.remove());
                    Example x = aligned.example;
                    int[] spans = aligned.spans;
                    write(data,x,spans);
                    frames+=x.mel.length;
                    for(int j=0;j<spans.length;j++) {
                        logSum[x.ids[j]]+=Math.log(spans[j]);
                        symbols[x.ids[j]]++;
                    }
                    if((i+1)%100==0)System.out.printf("Align train: %d/%d%n",i+1,accepted);
                }
            }
            try(var duration=output(run.resolve("duration-table.bin"))) {
                for(int i=0;i<counts.length;i++)duration.writeFloat(symbols[i]==0?4f:(float)Math.exp(logSum[i]/symbols[i]));
            }
            int evaluated=0;
            long validationFrames=0;
            Path held=run.resolve("holdout.bin");
            try(var data=output(held)) {
                data.writeInt(MAGIC); data.writeInt(0);
                for(Row row:validation) {
                    Example x=load(row);
                    if(x==null)continue;
                    write(data,x,align(x,prototypes));
                    evaluated++;
                    validationFrames+=x.mel.length;
                }
            }
            if(evaluated==0)throw new IOException("No usable held-out recordings");
            try(var header=new RandomAccessFile(held.toFile(),"rw")) {
                header.seek(4); header.writeInt(evaluated);
            }
            System.out.printf(Locale.ROOT,"Prepared train: %d/%d, %.3f h; held-out: %d/%d, %.3f h%n",
               accepted,training.size(),frames*256./16000/3600,evaluated,validation.size(),validationFrames*256./16000/3600);
        } finally {
            Files.deleteIfExists(raw);
        }
    }

    private static <T> T result(Future<T> future) throws IOException {
        try {
            return future.get();
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new InterruptedIOException("Interrupted while preparing speech data");
        } catch (ExecutionException failed) {
            if (failed.getCause() instanceof Error error) throw error;
            throw new IOException("Speech preparation worker failed", failed.getCause());
        }
    }

    private static Example load(Row row) {
        int[] ids=symbols(row.text);
        try {
            // Digits require verbalization; silently stripping them misaligns speech.
            if(row.text.chars().anyMatch(Character::isDigit)) throw new IOException("expand digits in transcript");
            if(row.text.chars().anyMatch(c -> c<128 && Character.isLetter(c)))
                throw new IOException("expand Latin words in transcript");
            float[][] mel=PrepareRecordedSpeech.recordedMel(row.wav);
            if(ids.length<2 || ids.length>mel.length || mel.length>2000)
                throw new IOException("unsupported text/audio length");
            return new Example(ids,mel);
        } catch(IOException | IllegalArgumentException e) {
            System.err.println("Skipped " + row.wav + ": " + e.getMessage());
            return null;
        }
    }

    private static int weight(int id) {
        char c=ALPHABET.charAt(id-1);
        return " .,;:!?".indexOf(c)>=0 ? 1 : 3;
    }

    private static int[] initial(int[] ids,int frames) {
        int total=Arrays.stream(ids).map(ScratchSpeech::weight).sum();
        int weight=0, previous=0;
        int[] spans=new int[ids.length];
        int free=frames-ids.length;
        for(int i=0;i<ids.length;i++) {
            weight+=weight(ids[i]);
            int end=i+1+(int)((long)free*weight/total);
            spans[i]=end-previous;
            previous=end;
        }
        return spans;
    }

    private static float[][] features(float[][] mel) {
        float[][] result=new float[mel.length][FEATURES];
        for(int t=0;t<mel.length;t++) {
            float mean=0;
            for(float b:mel[t])mean+=b/BINS;
            for(int b=0;b<BINS;b++)result[t][b/5]+=(mel[t][b]-.75f*mean)/5;
        }
        return result;
    }

    private static int[] align(Example x,double[][] prototypes) {
        int n=x.mel.length,m=x.ids.length;
        int[] prior=initial(x.ids,n);
        float[][] f=features(x.mel);
        int[][] back=new int[m][n+1];
        double[] previous=new double[n+1];
        Arrays.fill(previous,Double.POSITIVE_INFINITY);
        previous[0]=0;
        for(int j=0;j<m;j++) {
            double[] next=new double[n+1];
            Arrays.fill(next,Double.POSITIVE_INFINITY);
            double[] prefix=new double[n+1];
            double[] reference=prototypes[x.ids[j]];
            for(int t=0;t<n;t++) {
                double d=0;
                for(int k=0;k<FEATURES;k++) {
                    double diff=f[t][k]-reference[k];
                    d+=diff*diff/FEATURES;
                }
                prefix[t+1]=prefix[t]+d;
            }
            int max=3*prior[j]+3;
            for(int end=j+1;end<=n-(m-j-1);end++) {
                for(int len=1;len<=Math.min(max,end-j);len++) {
                    int start=end-len;
                    double duration=(len-prior[j])/(double)Math.max(2,prior[j]);
                    double score=previous[start]+prefix[end]-prefix[start]+.2*duration*duration;
                    if(score<next[end]) {
                        next[end]=score;
                        back[j][end]=len;
                    }
                }
            }
            previous=next;
        }
        if(!Double.isFinite(previous[n]))throw new IllegalStateException("No monotonic alignment");
        int[] spans=new int[m];
        int end=n;
        for(int j=m-1;j>=0;j--) {
            spans[j]=back[j][end];
            end-=spans[j];
        }
        if(end!=0)throw new IllegalStateException("Incomplete alignment");
        return spans;
    }

    private static DataOutputStream output(Path p) throws IOException {
        return new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(p,StandardOpenOption.CREATE_NEW)));
    }

    private static DataInputStream input(Path p) throws IOException {
        return new DataInputStream(new BufferedInputStream(Files.newInputStream(p)));
    }

    private static void pathHeader(Path p,int width,int symbols) throws IOException {
        try(var out=output(p)) {
            out.writeInt(0x4a474131);
            out.writeInt(symbols);
            out.writeInt(width);
        }
    }

    private static void write(DataOutputStream out,Example x,int[] spans) throws IOException {
        out.writeInt(x.ids.length);
        for(int id:x.ids)out.writeInt(id);
        for(int span:spans)out.writeInt(span);
        for(float[] row:x.mel)for(float bin:row)out.writeFloat(bin);
    }

    private static Example read(DataInputStream in) throws IOException {
        return readSample(in).example;
    }

    private record Sample(Example example,int[] spans) {}

    private static Sample readSample(DataInputStream in) throws IOException {
        int count=in.readInt();
        int[] ids=new int[count],spans=new int[count];
        int frames=0;
        for(int i=0;i<count;i++)ids[i]=in.readInt();
        for(int i=0;i<count;i++)frames+=(spans[i]=in.readInt());
        float[][] mel=new float[frames][];
        for(int t=0;t<frames;t++)mel[t]=DurationPredictor.read(in,BINS);
        return new Sample(new Example(ids,mel),spans);
    }

    private static void train(Path run,int epochs,float rate) throws IOException {
        if(epochs<1 || !Float.isFinite(rate) || rate<=0) throw new IllegalArgumentException("Invalid epochs or learning rate");
        Path initial=run.resolve("initial.bin");
        InitAcoustic.main(new String[]{run.resolve("shape.bin").toString(),run.resolve("train.bin").toString(),
                initial.toString(),"730"});
        var model=new AcousticPredictor(initial);
        double best=Double.POSITIVE_INFINITY;
        for(int epoch=1;epoch<=epochs;epoch++) {
            long epochStarted = System.nanoTime();
            double melSum=0,detailSum=0;
            int count;
            try(var in=input(run.resolve("train.bin"))) {
                if(in.readInt()!=MAGIC)throw new IOException("Bad train header");
                count=in.readInt();
                for(int i=0;i<count;i++) {
                    Sample s=readSample(in);
                    var metrics=model.trainStepWithMetrics(s.example.ids,s.spans,s.example.mel,rate);
                    if(!Double.isFinite(metrics.objective()))throw new IOException("Training loss is not finite");
                    melSum+=metrics.melL1();
                    detailSum+=metrics.boundaryDetailL1();
                    if((i+1)%25==0 || i+1==count) {
                        System.out.printf(Locale.ROOT,"Epoch %d/%d, %d/%d, mel L1 %.6f, boundary detail %.6f%n",
                            epoch,epochs,i+1,count,melSum/(i+1),detailSum/(i+1));
                    }
                }
            }
            double validation=evaluate(model,run.resolve("holdout.bin"));
            System.out.printf(Locale.ROOT,"Epoch %d complete: holdout mel L1 %.6f%n",epoch,validation);
            if(validation<best) {
                best=validation;
                Path checkpoint=run.resolve(String.format(Locale.ROOT,"epoch-%03d.bin",epoch));
                model.save(checkpoint);
                Files.writeString(run.resolve("best.txt"),checkpoint.getFileName()+"\n");
                System.out.println("Saved "+checkpoint);
            }
            double seconds = (System.nanoTime() - epochStarted) / 1e9;
            System.out.printf(Locale.ROOT, "Epoch %d wall time: %.2f s (%.2f records/s, including validation and checkpoint)%n",
                    epoch, seconds, count / seconds);
        }
    }

    private static double evaluate(AcousticPredictor model,Path data) throws IOException {
        double error=0;
        long cells=0;
        try(var in=input(data)) {
            if(in.readInt()!=MAGIC)throw new IOException("Bad holdout header");
            int count=in.readInt();
            for(int i=0;i<count;i++) {
                Sample s=readSample(in);
                float[][] predicted=model.mel(s.example.ids,s.spans);
                for(int t=0;t<predicted.length;t++)for(int b=0;b<BINS;b++) {
                    error+=Math.abs(predicted[t][b]-s.example.mel[t][b]);
                    cells++;
                }
            }
        }
        return error/cells;
    }

    private static void speak(Path run,Path wav,String text,Path hifiGan) throws IOException {
        if(text.chars().anyMatch(Character::isDigit) || text.chars().anyMatch(c -> c<128 && Character.isLetter(c))) {
            throw new IllegalArgumentException("Write numbers and Latin words in Russian");
        }
        int[] ids=symbols(text);
        if(ids.length<2 || ids.length>500)throw new IllegalArgumentException("Pass a short Russian sentence");
        int[] spans=new int[ids.length];
        float[] durations;
        try(var in=input(run.resolve("duration-table.bin"))) {
            durations=DurationPredictor.read(in,ALPHABET.length()+1);
        }
        for(int i=0;i<ids.length;i++)spans[i]=Math.clamp(Math.round(durations[ids[i]]),1,60);
        render(run, wav, ids, spans, hifiGan);
    }

    private static void speakAligned(Path run, Path frontendDir, Path wav, String text) throws IOException {
        var duration = new DurationPredictor(run.resolve("duration-java.bin"));
        try (var frontend = new RussianSpeechFrontend(frontendDir)) {
            int[] ids = frontend.encode(text);
            if (ids.length > 500) throw new IllegalArgumentException("Pass a short Russian sentence");
            render(run, wav, ids, duration.frames(ids), frontendDir.resolve("vocoder-java.onnx"));
        } catch (ai.onnxruntime.OrtException error) {
            throw new IOException("Russian speech frontend failed", error);
        }
    }

    private static void render(Path run, Path wav, int[] ids, int[] spans, Path hifiGan) throws IOException {
        var model = new AcousticPredictor(run.resolve(Files.readString(run.resolve("best.txt")).strip()));
        float[][] mel = model.mel(ids, spans);
        float[] audio;
        if (hifiGan == null) {
            audio = GriffinLimVocoder.waveform(mel, 32);
        } else {
            try (var vocoder = new HiFiGanVocoder(hifiGan)) {
                audio = vocoder.waveform(mel);
            } catch (ai.onnxruntime.OrtException error) {
                throw new IOException("HiFi-GAN synthesis failed", error);
            }
        }
        var pcm=java.nio.ByteBuffer.allocate(audio.length*2).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (float sample : audio) {
            if (!Float.isFinite(sample)) throw new IOException("Non-finite speech sample");
            pcm.putShort((short) Math.round(Math.clamp(sample, -.999f, .999f) * 32767));
        }
        SpeechSynthesizer.saveWave(pcm.array(),wav);
        System.out.println("Wrote "+wav);
    }
}
