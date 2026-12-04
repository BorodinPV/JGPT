#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ ! -f target/classes/com/veles/llm/jgpt/gui/JgptGui.class ]]; then
    echo 'JGPT GUI classes are missing. Run mvn compile before starting training.' >&2
    exit 1
fi

cp_file="$(mktemp)"
trap 'rm -f -- "$cp_file"' EXIT
mvn -q dependency:build-classpath -DincludeScope=runtime "-Dmdep.outputFile=$cp_file"
IFS=: read -r -a jars <<< "$(cat "$cp_file")"
modules=()
classpath=("$PWD/target/classes")
for jar in "${jars[@]}"; do
    case "$jar" in
        */org/openjfx/*/*/*-linux.jar|*/org/openjfx/*/*/*-linux-aarch64.jar) modules+=("$jar") ;;
        */org/openjfx/*) ;;
        *) classpath+=("$jar") ;;
    esac
done
if (( ${#modules[@]} == 0 )); then
    echo 'Maven did not resolve JavaFX libraries for Linux.' >&2
    exit 1
fi
module_path="$(IFS=:; echo "${modules[*]}")"
runtime_path="$(IFS=:; echo "${classpath[*]}")"
java_bin=java
if [[ -n "${JAVA_HOME:-}" ]]; then
    java_bin="$JAVA_HOME/bin/java"
fi
# Avoid native NVIDIA GLX crashes in the JavaFX ES2 renderer.
# This affects UI rendering only; model computation still uses CUDA.
prism_order="${JGPT_GUI_PRISM_ORDER:-sw}"
echo "[GUI] JavaFX renderer: $prism_order"
"$java_bin" "-Dprism.order=$prism_order" --enable-preview --enable-native-access=ALL-UNNAMED,javafx.graphics \
    --module-path "$module_path" --add-modules javafx.controls,jdk.incubator.vector \
    "-Djgpt.root=$PWD" -cp "$runtime_path" com.veles.llm.jgpt.gui.JgptGui
