package com.veles.llm.jgpt.gui;

import java.nio.charset.StandardCharsets;
import java.util.Base64;

import javafx.scene.Scene;

/** Тёмная тема. CSS встроен строкой и подключается как data:-URL, чтобы GUI собирался одним javac без ресурсов. */
final class Theme {

    private Theme() {}

    static final String BG = "#0d1b2a";
    static final String CARD = "#152a3d";
    static final String BORDER = "#345064";
    static final String TEXT = "#edf4fa";
    static final String MUTED = "#a8bdcc";
    static final String CYAN = "#36c9ef";
    static final String BLUE = "#36c9ef";
    static final String GREEN = "#27b995";
    static final String YELLOW = "#ffc52f";
    static final String RED = "#f04747";
    static final String PURPLE = "#a78bfa";

    private static final String CSS =
            """
            .root { -fx-base: %CARD%; -fx-background: %BG%; -fx-background-color: %BG%; -fx-text-fill: %TEXT%;
                    -fx-font-family: "Segoe UI", system-ui, sans-serif; -fx-font-size: 13px; -fx-accent: %CYAN%;
                    -fx-focus-color: %CYAN%; -fx-faint-focus-color: #36c9ef22; -fx-control-inner-background: %CARD%; }
            .dashboard-header { -fx-background-color: %BG%; -fx-padding: 14 18 12 18; }
            .dashboard-title { -fx-font-size: 23px; -fx-font-weight: bold; -fx-text-fill: %TEXT%; }
            .dashboard-subtitle { -fx-font-size: 12px; -fx-text-fill: %MUTED%; }
            .section-heading { -fx-background-color: #1b354b; -fx-text-fill: %TEXT%;
                               -fx-font-size: 11px; -fx-font-weight: bold; -fx-padding: 8 12; }
            .chart-panel { -fx-background-color: #15232f; -fx-border-color: %BORDER%;
                           -fx-border-radius: 4; -fx-background-radius: 4; }
            .label { -fx-text-fill: %TEXT%; }
            .muted { -fx-text-fill: %MUTED%; -fx-font-size: 11px; }
            .card { -fx-background-color: %CARD%; -fx-background-radius: 4; -fx-border-color: %BORDER%;
                    -fx-border-radius: 4; -fx-padding: 14; }
            .card-title { -fx-text-fill: %MUTED%; -fx-font-size: 11px; -fx-font-weight: bold; }
            .stat-value { -fx-text-fill: %TEXT%; -fx-font-size: 30px; -fx-font-weight: bold; }
            .cyan { -fx-text-fill: %CYAN%; } .blue { -fx-text-fill: %BLUE%; } .green { -fx-text-fill: %GREEN%; }
            .yellow { -fx-text-fill: %YELLOW%; } .red { -fx-text-fill: %RED%; } .purple { -fx-text-fill: %PURPLE%; }
            .tab-pane .tab-header-area .tab-header-background { -fx-background-color: %BG%; }
            .tab-pane .tab { -fx-background-color: %CARD%; -fx-background-radius: 6 6 0 0; -fx-padding: 6 16 6 16; }
            .tab-pane .tab:selected { -fx-background-color: #1b354b; }
            .tab-pane .tab .tab-label { -fx-text-fill: %MUTED%; -fx-font-size: 13px; }
            .tab-pane .tab:selected .tab-label { -fx-text-fill: %TEXT%; }
            .tab-pane .tab:selected .focus-indicator { -fx-border-color: transparent; }
            .button { -fx-background-color: #1b354b; -fx-text-fill: %TEXT%; -fx-background-radius: 6;
                      -fx-border-color: %BORDER%; -fx-border-radius: 6; -fx-padding: 6 14 6 14; -fx-cursor: hand; }
            .button:hover { -fx-background-color: #25465e; }
            .button:disabled { -fx-opacity: 0.45; }
            .button.primary { -fx-background-color: %CYAN%; -fx-text-fill: #04121a; -fx-font-weight: bold; -fx-border-color: transparent; }
            .button.primary:hover { -fx-background-color: #5ee2f5; }
            .button.danger { -fx-background-color: #3a1a1f; -fx-text-fill: #ff8a8a; -fx-border-color: #6b2a32; }
            .button.danger:hover { -fx-background-color: #4d2028; }
            .button.warn { -fx-background-color: #3a2f12; -fx-text-fill: %YELLOW%; -fx-border-color: #6b5620; }
            .combo-box, .choice-box, .text-field, .text-area, .spinner { -fx-background-color: #1b354b;
                      -fx-text-fill: %TEXT%; -fx-background-radius: 6; -fx-border-color: %BORDER%; -fx-border-radius: 6; }
            .combo-box .list-cell { -fx-text-fill: %TEXT%; -fx-background-color: transparent; }
            .combo-box-popup .list-view { -fx-background-color: %CARD%; -fx-border-color: %BORDER%; }
            .combo-box-popup .list-view .list-cell { -fx-text-fill: %TEXT%; -fx-background-color: %CARD%; }
            .combo-box-popup .list-view .list-cell:hover, .combo-box-popup .list-view .list-cell:filled:selected
                      { -fx-background-color: #25465e; }
            .text-area .content { -fx-background-color: #15232f; }
            .text-area, .text-field { -fx-prompt-text-fill: %MUTED%; -fx-highlight-fill: #36c9ef55; }
            .check-box { -fx-text-fill: %TEXT%; }
            .check-box .box { -fx-background-color: #1b354b; -fx-border-color: %BORDER%; -fx-border-radius: 3; -fx-background-radius: 3; }
            .check-box:selected .mark { -fx-background-color: %CYAN%; }
            .progress-bar .track { -fx-background-color: #1b354b; -fx-background-radius: 4; }
            .progress-bar .bar { -fx-background-color: linear-gradient(to right, %BLUE%, %CYAN%); -fx-background-radius: 4; -fx-padding: 5; }
            .slider .track { -fx-background-color: #1b354b; }
            .slider .thumb { -fx-background-color: %CYAN%; }
            .list-view, .table-view { -fx-background-color: %CARD%; -fx-border-color: %BORDER%; -fx-border-radius: 6; -fx-background-radius: 6; }
            .list-view .list-cell { -fx-background-color: transparent; -fx-text-fill: %TEXT%; -fx-padding: 2 6 2 6;
                                    -fx-font-family: "Cascadia Mono", Consolas, monospace; -fx-font-size: 12px; }
            .list-view .list-cell:filled:selected { -fx-background-color: #25465e; }
            .list-view .list-cell.log-step { -fx-text-fill: %TEXT%; }
            .list-view .list-cell.log-eval { -fx-text-fill: %GREEN%; }
            .list-view .list-cell.log-ckpt { -fx-text-fill: %PURPLE%; }
            .list-view .list-cell.log-fp16 { -fx-text-fill: %BLUE%; }
            .list-view .list-cell.log-warn { -fx-text-fill: %YELLOW%; }
            .list-view .list-cell.log-error { -fx-text-fill: %RED%; }
            .list-view .list-cell.log-other { -fx-text-fill: %MUTED%; }
            .log-error { -fx-fill: %RED%; }
            .table-view .column-header-background { -fx-background-color: #1b354b; -fx-background-radius: 6 6 0 0; }
            .table-view .column-header, .table-view .filler { -fx-background-color: transparent; -fx-border-color: %BORDER%; }
            .table-view .column-header .label { -fx-text-fill: %MUTED%; -fx-font-weight: bold; }
            .table-row-cell { -fx-background-color: %CARD%; -fx-text-fill: %TEXT%; -fx-border-color: transparent transparent %BORDER% transparent; }
            .table-row-cell:odd { -fx-background-color: #131927; }
            .table-row-cell:selected { -fx-background-color: #25465e; }
            .table-row-cell .table-cell { -fx-text-fill: %TEXT%; -fx-border-color: transparent; }
            .table-view .placeholder .label { -fx-text-fill: %MUTED%; }
            .chart { -fx-padding: 4; }
            .chart-plot-background { -fx-background-color: #15232f; }
            .chart-vertical-grid-lines, .chart-horizontal-grid-lines { -fx-stroke: #1b354b; }
            .chart-alternative-row-fill { -fx-fill: transparent; -fx-stroke: transparent; }
            .axis { -fx-tick-label-fill: %MUTED%; -fx-font-size: 10px; }
            .axis-label { -fx-text-fill: %MUTED%; }
            .chart-legend { -fx-background-color: transparent; }
            .chart-legend-item { -fx-text-fill: %MUTED%; }
            .chart-series-line { -fx-stroke-width: 1.6px; }
            .default-color0.chart-series-line { -fx-stroke: %BLUE%; }
            .default-color1.chart-series-line { -fx-stroke: %YELLOW%; }
            .default-color2.chart-series-line { -fx-stroke: %YELLOW%; }
            .default-color0.chart-line-symbol, .default-color1.chart-line-symbol, .default-color2.chart-line-symbol
                      { -fx-background-color: transparent, transparent; -fx-padding: 0; }
            .default-color1.chart-line-symbol { -fx-background-color: %GREEN%, #15232f; -fx-padding: 2.5px; -fx-background-radius: 3px; }
            .scroll-bar { -fx-background-color: %BG%; }
            .scroll-bar .thumb { -fx-background-color: #2b3549; -fx-background-radius: 4; }
            .scroll-bar .increment-button, .scroll-bar .decrement-button { -fx-background-color: transparent; -fx-padding: 0 4 0 4; }
            .scroll-bar .increment-arrow, .scroll-bar .decrement-arrow { -fx-background-color: %MUTED%; }
            .split-pane { -fx-background-color: %BG%; }
            .split-pane .split-pane-divider { -fx-background-color: %BORDER%; -fx-padding: 0 1 0 1; }
            .chat-user { -fx-text-fill: %CYAN%; -fx-font-weight: bold; }
            .chat-meta { -fx-text-fill: %MUTED%; -fx-font-size: 11px; }
            .chat-msg { -fx-background-color: #121826; -fx-background-radius: 8; -fx-border-color: %BORDER%;
                        -fx-border-radius: 8; -fx-padding: 8 10 8 10; }
            .chat-msg-user { -fx-border-color: #1a4a55; }
            .text-area.chat-bubble { -fx-background-color: transparent; -fx-background-insets: 0; -fx-background-radius: 0;
                        -fx-border-color: transparent; -fx-border-width: 0; -fx-padding: 0;
                        -fx-font-family: "Cascadia Mono", Consolas, monospace; -fx-font-size: 13px;
                        -fx-focus-color: transparent; -fx-faint-focus-color: transparent; }
            .text-area.chat-bubble .content { -fx-background-color: transparent; -fx-padding: 0; }
            .text-area.chat-bubble .scroll-pane { -fx-background-color: transparent; -fx-padding: 0; }
            .text-area.chat-bubble .scroll-bar { -fx-opacity: 0; -fx-pref-width: 0; -fx-pref-height: 0; -fx-padding: 0; }
            .text-area.chat-bubble:focused { -fx-background-color: transparent; -fx-border-color: transparent; }
            .tooltip { -fx-background-color: #1b354b; -fx-text-fill: %TEXT%; -fx-border-color: %BORDER%; }
            .dialog-pane { -fx-background-color: %CARD%; }
            .dialog-pane .label, .dialog-pane .content { -fx-text-fill: %TEXT%; }
            .dialog-pane .header-panel { -fx-background-color: #1b354b; }
            .dialog-pane .header-panel .label { -fx-text-fill: %TEXT%; -fx-font-size: 15px; }
            .titled-pane > .title { -fx-background-color: #1b354b; -fx-text-fill: %TEXT%; }
            .titled-pane > .content { -fx-background-color: %CARD%; -fx-border-color: %BORDER%; }
            """
                    .replace("%BG%", BG)
                    .replace("%CARD%", CARD)
                    .replace("%BORDER%", BORDER)
                    .replace("%TEXT%", TEXT)
                    .replace("%MUTED%", MUTED)
                    .replace("%CYAN%", CYAN)
                    .replace("%BLUE%", BLUE)
                    .replace("%GREEN%", GREEN)
                    .replace("%YELLOW%", YELLOW)
                    .replace("%RED%", RED)
                    .replace("%PURPLE%", PURPLE);

    static String stylesheetUrl() {
        return "data:text/css;base64," + Base64.getEncoder().encodeToString(CSS.getBytes(StandardCharsets.UTF_8));
    }

    static void apply(Scene scene) {
        scene.getStylesheets().add(stylesheetUrl());
    }
}
