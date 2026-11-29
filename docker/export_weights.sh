#!/bin/sh
# Weights stage of the Dockerfile: produce one .asmbin at $OUT from
#   - a pre-exported .asmbin in $WEIGHTS_IN (copied as is), or
#   - Qwen3-0.6B Hugging Face files in $WEIGHTS_IN (config.json, tokenizer.json,
#     model.safetensors), exported with scripts/export_weights.py, or
#   - with HF_DOWNLOAD=1 only: the same three files fetched from huggingface.co.
# No network access unless HF_DOWNLOAD=1.
set -eu

WEIGHTS_IN=${WEIGHTS_IN:-/weights}
OUT=${OUT:-/out/model.asmbin}
SCALE_DTYPE=${SCALE_DTYPE:-fp16}
HF_DOWNLOAD=${HF_DOWNLOAD:-0}
HF_REPO=${HF_REPO:-Qwen/Qwen3-0.6B}
HF_REVISION=${HF_REVISION:-main}
EXPORT_PY=${EXPORT_PY:-/src/scripts/export_weights.py}
FILES="config.json tokenizer.json model.safetensors"

mkdir -p "$(dirname "$OUT")"

n_asmbin=$(find "$WEIGHTS_IN" -maxdepth 1 -name '*.asmbin' -type f 2>/dev/null | wc -l)
have_hf=1
for f in $FILES; do [ -f "$WEIGHTS_IN/$f" ] || have_hf=0; done

if [ "$have_hf" = 0 ] && [ "$n_asmbin" = 1 ]; then
    src=$(find "$WEIGHTS_IN" -maxdepth 1 -name '*.asmbin' -type f)
    echo "weights: using pre-exported $src"
    cp "$src" "$OUT"
    exit 0
fi

if [ "$have_hf" = 0 ]; then
    if [ "$HF_DOWNLOAD" != 1 ]; then
        echo "weights: $WEIGHTS_IN has neither ($FILES) nor exactly one .asmbin." >&2
        echo "  Pass the directory with --build-context hf-weights=DIR (make image-* WEIGHTS=DIR)," >&2
        echo "  or opt in to a download from huggingface.co with --build-arg HF_DOWNLOAD=1." >&2
        exit 1
    fi
    WEIGHTS_IN=$(mktemp -d)
    echo "weights: downloading $HF_REPO@$HF_REVISION from huggingface.co"
    for f in $FILES; do
        python3 - "https://huggingface.co/$HF_REPO/resolve/$HF_REVISION/$f" "$WEIGHTS_IN/$f" <<'PY'
import shutil, sys, urllib.request
url, dst = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={"User-Agent": "llm-asm-docker-build"})
with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
    shutil.copyfileobj(r, f, 1 << 20)
print("  %s: %d bytes" % (dst.rsplit("/", 1)[-1], f.tell()))
PY
    done
fi

echo "weights: exporting $WEIGHTS_IN -> $OUT (scale dtype $SCALE_DTYPE)"
python3 "$EXPORT_PY" --model-dir "$WEIGHTS_IN" --out "$OUT" --scale-dtype "$SCALE_DTYPE"
