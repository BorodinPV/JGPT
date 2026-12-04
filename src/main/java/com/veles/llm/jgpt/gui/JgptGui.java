package com.veles.llm.jgpt.gui;

import java.util.List;
import java.util.Objects;

import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Rectangle2D;
import javafx.geometry.Pos;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.layout.HBox;
import javafx.scene.Scene;
import javafx.scene.control.Label;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.VBox;
import javafx.scene.control.Tab;
import javafx.scene.control.TabPane;
import javafx.stage.Screen;
import javafx.stage.Stage;

/**
 * Десктопный GUI JGPT (JavaFX из Liberica Full): обучение (старт/стоп, живые графики), лог, чекпоинты, чат с моделью.
 *
 * <p>Запуск: {@code scripts\windows\jgpt-gui.cmd}. Обучение — отдельный процесс ({@code jgpt-train-*.cmd}), метрики —
 * {@code state/stats.json}; чат грузит веса в этот JVM.
 */
public final class JgptGui extends Application {

    private TrainingTab trainingTab;
    private LogTab logTab;
    private ChatEngine chatEngine;
    private ChatTab chatTab;
    private SpeechTab speechTab;

    public static void main(String[] args) {
        launch(args);
    }

    @Override
    public void start(Stage stage) {
        ProjectPaths paths = ProjectPaths.detect();
        List<TrainRun> runs = TrainRun.discover(paths);
        ModelCatalog catalog = new ModelCatalog(paths, runs);
        TrainingProcess proc = new TrainingProcess(paths);
        chatEngine = new ChatEngine(paths);

        trainingTab = new TrainingTab(paths, proc, runs);
        TrainRun initialLog = runs.stream().filter(r -> r.name().equals("28L-wide-sft")).findFirst()
                .orElse(runs.isEmpty() ? null : runs.get(0));
        logTab = new LogTab(runs, initialLog);
        chatTab = new ChatTab(paths, catalog, chatEngine);
        speechTab = new SpeechTab(paths);
        TabPane tabs = new TabPane();
        CheckpointsTab ckptTab = new CheckpointsTab(paths, catalog, entry -> {
            tabs.getSelectionModel().select(3);
            chatTab.openModel(entry);
        });

        tabs.getTabs().addAll(
                tab("Обучение", trainingTab),
                tab("Лог", logTab),
                tab("Чекпоинты", ckptTab),
                tab("Чат", chatTab),
                tab("Синтез речи", speechTab));
        tabs.setTabClosingPolicy(TabPane.TabClosingPolicy.UNAVAILABLE);
        tabs.getSelectionModel().selectedItemProperty().addListener((_, _, t) -> {
            logTab.setActive(t != null && "Лог".equals(t.getText()));
            if (t != null && "Чекпоинты".equals(t.getText())) {
                ckptTab.reload();
            }
            if (t != null && "Чат".equals(t.getText())) {
                chatTab.refreshModels();
            }
        });

        // -Djgpt.gui.tab=N — открыть вкладку N при старте (для скриптов/скриншотов).
        try {
            int idx = Integer.parseInt(System.getProperty("jgpt.gui.tab", "0"));
            if (idx >= 0 && idx < tabs.getTabs().size()) {
                tabs.getSelectionModel().select(idx);
            }
        } catch (NumberFormatException _) {
            // по умолчанию первая вкладка
        }
        logTab.setActive("Лог".equals(tabs.getSelectionModel().getSelectedItem().getText()));

        // JavaFX screen bounds are logical coordinates: HiDPI scaling is already applied.
        // Visual bounds exclude desktop panels/taskbars; do not scale them a second time.
        Rectangle2D bounds = Screen.getPrimary().getVisualBounds();
        double width = Math.min(1380, bounds.getWidth());
        double height = Math.min(860, bounds.getHeight());
        Label heading = new Label("JGPT / Training Analytics");
        heading.getStyleClass().add("dashboard-title");
        Label subtitle = new Label("Обучение · валидация · чекпоинты · чат · синтез речи");
        subtitle.getStyleClass().add("dashboard-subtitle");
        VBox headerText = new VBox(4, heading, subtitle);
        ImageView logo = new ImageView(appIcon(128));
        logo.setFitWidth(52);
        logo.setFitHeight(52);
        logo.setPreserveRatio(true);
        HBox header = new HBox(14, logo, headerText);
        header.setAlignment(Pos.CENTER_LEFT);
        header.getStyleClass().add("dashboard-header");
        BorderPane shell = new BorderPane(tabs);
        shell.setTop(header);
        Scene scene = new Scene(shell);
        Theme.apply(scene);
        stage.setTitle("JGPT — " + paths.root());
        stage.setScene(scene);
        stage.getIcons().addAll(appIcon(32), appIcon(64), appIcon(128), appIcon(256));
        stage.setMinWidth(Math.min(1000, bounds.getWidth()));
        stage.setMinHeight(Math.min(640, bounds.getHeight()));
        stage.setWidth(width);
        stage.setHeight(height);
        stage.setX(bounds.getMinX() + (bounds.getWidth() - width) / 2);
        stage.setY(bounds.getMinY() + (bounds.getHeight() - height) / 2);
        stage.setMaximized(true);
        stage.show();
    }

    private static Image appIcon(int size) {
        String resource = "icons/jgpt-" + size + ".png";
        return new Image(Objects.requireNonNull(JgptGui.class.getResource(resource), resource).toExternalForm());
    }

    private static Tab tab(String title, javafx.scene.Node content) {
        Tab t = new Tab(title, content);
        t.setClosable(false);
        return t;
    }

    @Override
    public void stop() {
        if (trainingTab != null) {
            trainingTab.shutdown();
        }
        if (logTab != null) {
            logTab.shutdown();
        }
        if (chatTab != null) {
            chatTab.shutdown();
        }
        if (speechTab != null) {
            speechTab.shutdown();
        }
        if (chatEngine != null) {
            chatEngine.shutdown();
        }
        Platform.exit();
    }
}
