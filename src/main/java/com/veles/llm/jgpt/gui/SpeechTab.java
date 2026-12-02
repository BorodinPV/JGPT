package com.veles.llm.jgpt.gui;

import com.veles.llm.jgpt.tts.RussianSpeechFrontend;
import com.veles.llm.jgpt.tts.SpeechIntonation;
import com.veles.llm.jgpt.tts.SpeechSynthesizer;
import javafx.application.Platform;
import javafx.collections.FXCollections;
import javafx.concurrent.Task;
import javafx.geometry.Insets;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.TextArea;
import javafx.scene.layout.FlowPane;
import javafx.scene.layout.Priority;
import javafx.scene.layout.VBox;
import javafx.stage.FileChooser;

import java.nio.file.Path;
import java.util.Locale;

final class SpeechTab extends VBox {
    private final Path models;
    private final ChatSpeech player;
    private final TextArea text = new TextArea();
    private final ComboBox<SpeechIntonation> intonation =
            new ComboBox<>(FXCollections.observableArrayList(SpeechIntonation.values()));
    private final CheckBox correction = new CheckBox("Корректор нижней полосы");
    private final Button generate = new Button("Сгенерировать");
    private final Button play = new Button("Прослушать");
    private final Button stop = new Button("Остановить");
    private final Button save = new Button("Сохранить WAV…");
    private final Label status = new Label();
    private byte[] audio;
    private boolean playing;
    private Task<byte[]> generation;

    SpeechTab(ProjectPaths paths) {
        models = ChatSpeech.modelDirectory(paths);
        player = new ChatSpeech(paths);
        setPadding(new Insets(14));
        setSpacing(10);
        text.setPromptText("Введите текст для озвучки");
        text.setWrapText(true);
        var textLabel = new Label("Текст");
        textLabel.setLabelFor(text);
        textLabel.getStyleClass().add("card-title");

        intonation.setValue(SpeechIntonation.NEUTRAL);
        var intonationLabel = new Label("Интонация");
        intonationLabel.setLabelFor(intonation);
        correction.setSelected(true);
        var hint = new Label();
        hint.setWrapText(true);
        hint.getStyleClass().add("muted");
        hint.textProperty().bind(intonation.valueProperty().map(style -> switch (style) {
            case NEUTRAL -> "Сохраняет пунктуацию текста.";
            case QUESTION -> "Добавляет вопросительную интонацию в конце текста.";
            case EXCLAMATION -> "Добавляет восклицательную интонацию в конце текста.";
            case CALM -> "Замедляет речь и завершает текст точкой.";
        }));

        generate.getStyleClass().add("primary");
        status.setWrapText(true);
        var settings = new FlowPane(10, 8, intonationLabel, intonation, correction);
        var actions = new FlowPane(8, 8, generate, play, stop, save);
        var card = new VBox(10, textLabel, text, settings, hint, actions, status);
        card.getStyleClass().add("card");
        VBox.setVgrow(card, Priority.ALWAYS);
        VBox.setVgrow(text, Priority.ALWAYS);
        getChildren().add(card);
        text.textProperty().addListener((_, _, _) -> invalidateAudio());
        intonation.valueProperty().addListener((_, _, _) -> invalidateAudio());
        correction.selectedProperty().addListener((_, _, _) -> invalidateAudio());
        generate.setOnAction(_ -> generate());
        play.setOnAction(_ -> play());
        stop.setOnAction(_ -> player.stop());
        save.setOnAction(_ -> save());
        updateButtons();
    }

    private void invalidateAudio() {
        audio = null;
        status.setText("");
        updateButtons();
    }

    private void generate() {
        String input = text.getText();
        SpeechIntonation style = intonation.getValue();
        Path corrector = correction.isSelected() ? models.resolve("attention-correction-60.onnx") : null;
        audio = null;
        generation = new Task<>() {
            @Override
            protected byte[] call() throws Exception {
                try (var frontend = new RussianSpeechFrontend(models);
                     var synthesizer = new SpeechSynthesizer(models.resolve("duration-java.bin"),
                             models.resolve("acoustic-java.bin"), models.resolve("vocoder-java.onnx"), corrector)) {
                    return synthesizer.pcm(frontend, input, style, false);
                }
            }
        };
        generation.setOnSucceeded(event -> {
            audio = generation.getValue();
            generation = null;
            status.setText(String.format(Locale.getDefault(), "Готово · %.1f с", audio.length / 32000.0));
            updateButtons();
        });
        generation.setOnFailed(event -> {
            status.setText("Ошибка синтеза — " + generation.getException().getMessage());
            generation = null;
            updateButtons();
        });
        status.setText("Генерация речи…");
        updateButtons();
        Thread.ofPlatform().daemon().name("jgpt-speech-generate").start(generation);
    }

    private void play() {
        playing = true;
        status.setText("Воспроизведение…");
        updateButtons();
        player.play(audio, error -> Platform.runLater(() -> {
            playing = false;
            status.setText(error == null ? "Готово" : "Ошибка воспроизведения — " + error.getMessage());
            updateButtons();
        }));
    }

    private void save() {
        var chooser = new FileChooser();
        chooser.setTitle("Сохранить озвучку");
        chooser.setInitialFileName("speech.wav");
        chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("Аудио WAV", "*.wav"));
        var file = chooser.showSaveDialog(getScene().getWindow());
        if (file == null) return;
        try {
            SpeechSynthesizer.saveWave(audio, file.toPath());
            status.setText("Сохранено — " + file.getAbsolutePath());
        } catch (java.io.IOException error) {
            status.setText("Ошибка сохранения — " + error.getMessage());
        }
    }

    private void updateButtons() {
        boolean busy = generation != null || playing;
        text.setDisable(busy);
        intonation.setDisable(busy);
        correction.setDisable(busy);
        generate.setDisable(busy || text.getText().isBlank());
        play.setDisable(busy || audio == null);
        save.setDisable(busy || audio == null);
        stop.setDisable(!playing);
    }

    void shutdown() {
        player.stop();
        if (generation != null) generation.cancel();
    }
}
