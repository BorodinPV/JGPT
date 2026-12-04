#!/usr/bin/env bash
set -euo pipefail

[[ $# == 3 ]] || { echo "Usage: jgpt-compare-tts-runs.sh RUN_A RUN_B NEW_OUTPUT_DIR" >&2; exit 2; }
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
java_home=${JAVA_HOME:-$(dirname "$(dirname "$(realpath "$(command -v javac)")")")}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

(cd "$root"; mvn -q compile dependency:build-classpath "-Dmdep.outputFile=$work/classpath" -DincludeScope=runtime)
classpath="$root/target/classes:$(cat "$work/classpath")"
"$java_home/bin/javac" --add-modules=jdk.incubator.vector -cp "$classpath" \
    -d "$work" "$root/src/test/java/com/veles/llm/jgpt/tts/CompareAcoustic.java"
"$java_home/bin/java" --add-modules=jdk.incubator.vector -cp "$classpath:$work" \
    com.veles.llm.jgpt.tts.CompareAcoustic "$@" | tee "$work/comparison.log"
cp -- "$work/comparison.log" "$3/comparison.log"
