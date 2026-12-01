#!/bin/bash
# Write a charsiu config for Qwen3-0.6B on the NPU with 256-wide int4 groups.
# Run as the user that will run charsiu (no sudo):
#   ./rock-4d/setup/setup-charsiu-config.sh
#
# The default 1024-wide group decodes at ~27 tok/s but destroys the 0.6B
# model's quality; 256 recovers usable raw completion at ~20.7 tok/s.
set -euo pipefail

MODEL_DIR=${CHARSIU_MODELS_DIR:-$HOME/.charsiu/models}
MODEL="$MODEL_DIR/Qwen3-0.6B-Q4_0.gguf"
CONF="$HOME/.charsiu/config-qwen3-06b-256.ini"

mkdir -p "$MODEL_DIR" "$HOME/.charsiu"
if [ ! -f "$MODEL" ]; then
    echo "warning: $MODEL is missing; fetch it with:" >&2
    echo "  curl -L -o \"$MODEL\" \\" >&2
    echo "    https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf" >&2
fi

cat > "$CONF" <<EOF
# Qwen3-0.6B on the RK3576 NPU with 256-wide int4 groups.
# Use raw completion (-p) with Qwen3 at int4; its chat template repeats
# tokens at this quantisation. Use Llama-3.2-1B for chat.
[model]
path = $MODEL

[run]
threads = 4
context = 512
cpus = 4-7

[npu]
enable = yes
kslice = 256
maxn = 262144
coef_elems = 65536

[debug]
enable = no

[extra]

[update]
channel = stable
EOF

echo "wrote $CONF"
echo "run:"
echo "  charsiu --config \"$CONF\" bench"
echo "  charsiu --config \"$CONF\" -p \"The capital of France is\" -n 32 -q"
