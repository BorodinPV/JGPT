package com.veles.llm.jgpt.gui;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import com.veles.llm.jgpt.model.DecodeSampling;

import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Slider;
import javafx.scene.control.TextArea;
import javafx.scene.control.Tooltip;
import javafx.scene.input.Clipboard;
import javafx.scene.input.ClipboardContent;
import javafx.scene.input.KeyCode;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.scene.text.Text;

/** Вкладка «Чат»: модель в процессе GUI, потоковый ответ, настройки сэмплинга. */
final class ChatTab extends BorderPane {

    private final ProjectPaths paths;
    private final ModelCatalog catalog;
    private final ChatEngine engine;
    private final ChatSpeech speech;

    private final ComboBox<ModelCatalog.ModelEntry> modelBox = new ComboBox<>();
    private final Button loadBtn = new Button("Загрузить");
    private final Button unloadBtn = new Button("Выгрузить");
    private final Label modelStatus = new Label("модель не загружена");
    private final Label vramWarn = new Label();
    private final CheckBox templateBox = new CheckBox("шаблон <user>/<assistant>");
    private final Slider temperature = slider(0, 1.5, 0.65, 0.05);
    private final Slider topK = slider(0, 100, 40, 1);
    private final Slider topP = slider(0.5, 1.0, 0.90, 0.01);
    private final Slider repPenalty = slider(1.0, 1.6, 1.05, 0.01);
    private final Slider maxNew = slider(16, 512, 256, 8);
    private final VBox transcript = new VBox(8);
    private final ScrollPane scroll = new ScrollPane(transcript);
    private final TextArea input = new TextArea();
    private final Button sendBtn = new Button("Отправить");
    private final Button stopBtn = new Button("Стоп");
    private final Button clearBtn = new Button("Новый диалог");

    private final List<ChatEngine.Turn> history = new ArrayList<>();
    private TextArea currentAnswer;
    private Button currentSpeak;
    private Button playingButton;
    private boolean generating;

    ChatTab(ProjectPaths paths, ModelCatalog catalog, ChatEngine engine) {
        this.paths = paths;
        this.catalog = catalog;
        this.engine = engine;
        this.speech = new ChatSpeech(paths);
        setPadding(new Insets(10));
        setTop(buildModelBar());
        setCenter(buildCenter());
        setRight(buildSettings());
        refreshModels();
    }

    // ── UI ────────────────────────────────────────────────────────────────

    private VBox buildModelBar() {
        modelBox.setPrefWidth(340);
        modelBox.setTooltip(new Tooltip("checkpoints\\<каталог>\\model_*.bin с известным пресетом (env/*.env)"));
        templateBox.setTooltip(new Tooltip("Как InferChat без --raw; снимите галку для режима --raw"));
        Button refresh = new Button("↻");
        refresh.setOnAction(_ -> refreshModels());
        loadBtn.getStyleClass().add("primary");
        loadBtn.setOnAction(_ -> load(modelBox.getValue()));
        unloadBtn.setOnAction(_ -> unload());
        unloadBtn.setDisable(true);
        modelStatus.getStyleClass().add("muted");
        vramWarn.getStyleClass().add("yellow");
        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);
        HBox row1 = new HBox(8, new Label("Модель:"), modelBox, refresh, loadBtn, unloadBtn, spacer, templateBox);
        row1.setAlignment(Pos.CENTER_LEFT);
        HBox row2 = new HBox(16, modelStatus, vramWarn);
        VBox box = new VBox(6, row1, row2);
        box.getStyleClass().add("card");
        BorderPane.setMargin(box, new Insets(0, 0, 10, 0));
        modelBox.valueProperty().addListener((_, _, e) -> {
            if (e != null && !engine.isLoaded()) {
                templateBox.setSelected(e.preset().flag("JGPT_SFT"));
            }
        });
        return box;
    }

    private VBox buildCenter() {
        transcript.setPadding(new Insets(10));
        transcript.setFillWidth(true);
        scroll.setFitToWidth(true);
        scroll.setStyle("-fx-background: #0b0f18; -fx-background-color: #0b0f18; -fx-border-color: " + Theme.BORDER + ";");
        transcript.setStyle("-fx-background-color: #0b0f18;");
        transcript.heightProperty().addListener((_, _, _) -> scroll.setVvalue(1.0));
        VBox.setVgrow(scroll, Priority.ALWAYS);

        input.setPromptText("Вопрос (Enter — отправить, Shift+Enter — новая строка)");
        input.setPrefRowCount(3);
        input.setWrapText(true);
        input.setOnKeyPressed(ev -> {
            if (ev.getCode() == KeyCode.ENTER && !ev.isShiftDown()) {
                ev.consume();
                send();
            }
        });
        sendBtn.getStyleClass().add("primary");
        sendBtn.setOnAction(_ -> send());
        stopBtn.getStyleClass().add("warn");
        stopBtn.setOnAction(_ -> engine.cancelGeneration());
        stopBtn.setDisable(true);
        clearBtn.setOnAction(_ -> {
            speech.stop();
            history.clear();
            transcript.getChildren().clear();
        });
        VBox buttons = new VBox(6, sendBtn, stopBtn, clearBtn);
        for (Button b : List.of(sendBtn, stopBtn, clearBtn)) {
            b.setMaxWidth(Double.MAX_VALUE);
        }
        HBox inputRow = new HBox(8, input, buttons);
        HBox.setHgrow(input, Priority.ALWAYS);
        VBox center = new VBox(8, scroll, inputRow);
        BorderPane.setMargin(center, new Insets(0, 10, 0, 0));
        return center;
    }

    private VBox buildSettings() {
        VBox box = new VBox(10,
                title("СЭМПЛИНГ"),
                labeled("temperature", temperature, "%.2f", "0 = жадный argmax; InferChat: 0.65"),
                labeled("top-k", topK, "%.0f", "0 = выкл.; InferChat: 40"),
                labeled("top-p", topP, "%.2f", "1.0 = выкл.; InferChat: 0.90"),
                labeled("repetition penalty", repPenalty, "%.2f", "1.0 = выкл.; InferChat: 1.05"),
                labeled("max new tokens", maxNew, "%.0f", "InferChat: 256"));
        box.getStyleClass().add("card");
        box.setPrefWidth(250);
        return box;
    }

    private static Label title(String s) {
        Label l = new Label(s);
        l.getStyleClass().add("card-title");
        return l;
    }

    private static Slider slider(double min, double max, double val, double step) {
        Slider s = new Slider(min, max, val);
        s.setBlockIncrement(step);
        s.setMajorTickUnit(Math.max(step, (max - min) / 4));
        s.setSnapToTicks(false);
        return s;
    }

    private static VBox labeled(String name, Slider s, String fmt, String hint) {
        Label value = new Label(String.format(Locale.ROOT, fmt, s.getValue()));
        value.getStyleClass().add("cyan");
        s.valueProperty().addListener((_, _, v) -> value.setText(String.format(Locale.ROOT, fmt, v.doubleValue())));
        Region sp = new Region();
        HBox.setHgrow(sp, Priority.ALWAYS);
        HBox head = new HBox(6, new Label(name), sp, value);
        Label h = new Label(hint);
        h.getStyleClass().add("muted");
        return new VBox(2, head, s, h);
    }

    // ── модель ────────────────────────────────────────────────────────────

    void refreshModels() {
        ModelCatalog.ModelEntry sel = modelBox.getValue();
        List<ModelCatalog.ModelEntry> models = catalog.models();
        modelBox.getItems().setAll(models);
        if (sel != null) {
            models.stream().filter(m -> m.file().equals(sel.file())).findFirst().ifPresent(modelBox::setValue);
        }
        if (modelBox.getValue() == null && !models.isEmpty()) {
            models.stream()
                    .filter(m -> m.file().getFileName().toString().equals("model_best.bin"))
                    .findFirst()
                    .ifPresentOrElse(modelBox::setValue, () -> modelBox.setValue(models.get(0)));
        }
    }

    /** Из вкладки «Чекпоинты»: выбрать и загрузить. */
    void openModel(ModelCatalog.ModelEntry entry) {
        refreshModels();
        modelBox.getItems().stream().filter(m -> m.file().equals(entry.file())).findFirst()
                .ifPresentOrElse(modelBox::setValue, () -> {
                    modelBox.getItems().add(0, entry);
                    modelBox.setValue(entry);
                });
        load(entry);
    }

    private void load(ModelCatalog.ModelEntry entry) {
        if (entry == null || generating) {
            return;
        }
        loadBtn.setDisable(true);
        modelStatus.setText("загрузка " + entry + " …");
        vramWarn.setText(TrainingProcess.findTrainerJava().isPresent()
                ? "идёт обучение: модель чата займёт ещё ~0.7 ГБ VRAM" : "");
        engine.load(entry).whenComplete((desc, err) -> Platform.runLater(() -> {
            loadBtn.setDisable(false);
            if (err != null) {
                Throwable c = err.getCause() != null ? err.getCause() : err;
                modelStatus.setText("ошибка: " + c.getMessage());
                modelStatus.getStyleClass().add("red");
                unloadBtn.setDisable(true);
                return;
            }
            modelStatus.getStyleClass().remove("red");
            modelStatus.setText(entry + "  ·  " + desc);
            unloadBtn.setDisable(false);
            templateBox.setSelected(entry.preset().flag("JGPT_SFT") && engine.hasRoleTokens());
            templateBox.setDisable(!engine.hasRoleTokens());
        }));
    }

    private void unload() {
        engine.unload().whenComplete((_, _) -> Platform.runLater(() -> {
            modelStatus.setText("модель не загружена");
            unloadBtn.setDisable(true);
        }));
    }

    // ── диалог ────────────────────────────────────────────────────────────

    private void send() {
        String q = input.getText() == null ? "" : input.getText().trim();
        if (q.isEmpty() || generating) {
            return;
        }
        if (!engine.isLoaded()) {
            modelStatus.setText("сначала загрузите модель");
            return;
        }
        input.clear();
        history.add(new ChatEngine.Turn(true, q));
        addMessage("Вы", q, true);
        currentAnswer = addMessage("Модель", "", false);
        generating = true;
        sendBtn.setDisable(true);
        stopBtn.setDisable(false);
        loadBtn.setDisable(true);
        long t0 = System.nanoTime();
        DecodeSampling sampling =
                new DecodeSampling(
                        (float) temperature.getValue(),
                        (int) Math.round(topK.getValue()),
                        (float) topP.getValue(),
                        (float) repPenalty.getValue(),
                        0);
        int maxNewTokens = (int) Math.round(maxNew.getValue());
        engine.generate(history, templateBox.isSelected(), sampling, maxNewTokens, piece -> Platform.runLater(() -> {
            if (currentAnswer == null) {
                return;
            }
            if (piece.startsWith("\u0000")) {
                currentAnswer.setText(piece.substring(1));
            } else {
                currentAnswer.setText(currentAnswer.getText() + piece);
            }
        })).whenComplete((answer, err) -> Platform.runLater(() -> {
            generating = false;
            sendBtn.setDisable(false);
            stopBtn.setDisable(true);
            loadBtn.setDisable(false);
            if (err != null) {
                Throwable c = err.getCause() != null ? err.getCause() : err;
                Label errLabel = new Label("ошибка генерации: " + c.getMessage());
                errLabel.getStyleClass().add("red");
                transcript.getChildren().add(errLabel);
                if (!history.isEmpty()) history.remove(history.size() - 1);
                currentAnswer = null;
                currentSpeak = null;
                return;
            }
            String a = answer == null ? "" : answer;
            if (currentAnswer != null) {
                currentAnswer.setText(a);
            }
            history.add(new ChatEngine.Turn(false, a));
            double sec = (System.nanoTime() - t0) / 1e9;
            Label meta = new Label(String.format(Locale.ROOT, "%.1f с", sec));
            meta.getStyleClass().add("chat-meta");
            if (currentAnswer != null && currentAnswer.getParent() instanceof VBox card) {
                card.getChildren().add(meta);
            }
            if (currentSpeak != null) currentSpeak.setDisable(a.isBlank());
            currentAnswer = null;
            currentSpeak = null;
        }));
    }

    /**
     * Карточка сообщения. Тело — нередактируемый {@link TextArea}: переносы и пробелы модели не схлопываются,
     * текст можно выделить и скопировать (Ctrl+C или кнопка).
     */
    private TextArea addMessage(String role, String body, boolean user) {
        Label who = new Label(role);
        who.getStyleClass().add(user ? "chat-user" : "muted");
        Button copy = new Button("Копировать");
        TextArea area = bubble(body);
        copy.setOnAction(_ -> copyText(area.getText(), copy));
        Region gap = new Region();
        HBox.setHgrow(gap, Priority.ALWAYS);
        HBox head = new HBox(8, who, gap, copy);
        head.setAlignment(Pos.CENTER_LEFT);
        VBox card = new VBox(4, head, area);
        card.getStyleClass().add("chat-msg");
        if (user) {
            card.getStyleClass().add("chat-msg-user");
        }
        if (!user) {
            Button speak = new Button("Озвучить");
            speak.setDisable(body == null || body.isBlank());
            speak.setOnAction(_ -> toggleSpeech(area.getText(), speak, card));
            head.getChildren().add(head.getChildren().size() - 1, speak);
            currentSpeak = speak;
        }
        transcript.getChildren().add(card);
        return area;
    }

    private void toggleSpeech(String text, Button button, VBox card) {
        if (playingButton == button) {
            speech.stop();
            return;
        }
        if (playingButton != null) return;
        playingButton = button;
        button.setText("Стоп озвучки");
        speech.play(text, failure -> Platform.runLater(() -> {
            playingButton = null;
            button.setText("Озвучить");
            if (failure != null && card.getParent() != null) {
                Label message = new Label("Ошибка озвучки: " + failure.getMessage());
                message.setWrapText(true);
                message.getStyleClass().add("red");
                card.getChildren().add(message);
            }
        }));
    }

    void shutdown() {
        speech.stop();
    }

    private static TextArea bubble(String body) {
        TextArea area = new TextArea(body == null ? "" : body);
        area.setEditable(false);
        area.setWrapText(true);
        area.setFocusTraversable(true);
        area.getStyleClass().add("chat-bubble");
        area.setMinHeight(Region.USE_PREF_SIZE);
        area.setMaxHeight(Region.USE_PREF_SIZE);
        Runnable fit = () -> fitBubble(area);
        area.textProperty().addListener((_, _, _) -> Platform.runLater(fit));
        area.widthProperty().addListener((_, _, _) -> Platform.runLater(fit));
        Platform.runLater(fit);
        return area;
    }

    /** Высота по содержимому: переносы модели и перенос по ширине карточки, без внутреннего скролла. */
    private static void fitBubble(TextArea area) {
        area.applyCss();
        String raw = area.getText();
        Text probe = new Text(raw == null || raw.isEmpty() ? " " : raw);
        probe.setFont(area.getFont());
        double wrap = area.getWidth() > 40 ? area.getWidth() - 16 : 480;
        probe.setWrappingWidth(wrap);
        double h = Math.max(28, probe.getLayoutBounds().getHeight() + 12);
        if (Math.abs(area.getPrefHeight() - h) > 1) {
            area.setPrefHeight(h);
        }
    }

    private static void copyText(String text, Button copy) {
        ClipboardContent content = new ClipboardContent();
        content.putString(text == null ? "" : text);
        Clipboard.getSystemClipboard().setContent(content);
        copy.setText("Скопировано");
        Thread.ofVirtual().start(() -> {
            try {
                Thread.sleep(1200);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
            }
            Platform.runLater(() -> copy.setText("Копировать"));
        });
    }
}
