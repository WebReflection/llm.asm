#!/bin/bash
# Decode benchmark for the ROCK 4D A64 build.
#   MODEL_DIR=/path/to/models ./rock-4d/bench.sh [MODEL.asmbin]
# Runs the same 34-token prompt / 128 generated tokens as the Pi 5
# reproduction in upstream issue #76. Threads 1/2/4 are pinned to the A72
# cluster (4-7); 7 and 8 use all CPUs.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$REPO/build/rock-4d/a64/fast/asm-llm}
MODEL_DIR=${MODEL_DIR:-$REPO/models}
THREADS=${THREADS:-1 2 4 7 8}
PROMPT=${PROMPT:-'Write a long list of numbered facts about the solar system: 1.'}

[ -x "$BIN" ] || { echo "missing $BIN; run ./rock-4d/build.sh first" >&2; exit 1; }

models=()
if [ "$#" -gt 0 ]; then
    models=("$@")
else
    for name in q4_0-embed q4_0 q4_k q8_0; do
        f="$MODEL_DIR/qwen3-0.6b-$name.asmbin"
        [ -f "$f" ] && models+=("$f")
    done
fi
if [ "${#models[@]}" -eq 0 ]; then
    echo "no models in $MODEL_DIR; export them first (see rock-4d/models.md)" >&2
    exit 1
fi

echo "bin:    $BIN"
echo "prompt: $PROMPT"
echo

for model in "${models[@]}"; do
    echo "=== $(basename "$model") ($(du -h "$model" | cut -f1)) ==="
    printf '%-3s %10s\n' "t" "tok/s"
    for t in $THREADS; do
        if [ "$t" -le 4 ] && command -v taskset >/dev/null 2>&1; then
            run=(taskset -c 4-7)
        else
            run=()
        fi
        line=$("${run[@]}" "$BIN" -m "$model" --raw -p "$PROMPT" -n 128 -t "$t" \
               2>&1 >/dev/null | grep 'decode :' | tail -1 || true)
        tps=$(printf '%s\n' "$line" | sed -n 's/.*(\([0-9.]*\) tok\/s.*/\1/p')
        if [ -n "$tps" ]; then
            printf '%-3s %10s\n' "$t" "$tps"
        else
            printf '%-3s %10s\n' "$t" "failed"
        fi
    done
    echo
done
