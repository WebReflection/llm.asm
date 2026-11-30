#!/bin/sh
# 1-upload-source.sh -- pack the checked-out tree and the boot configuration
# for the helper instance. Run on the workstation.
. "$(dirname "$0")/config.sh"

RUN=$(date -u +%Y%m%d-%H%M%S)
put run "$RUN"
TOKEN=$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 24)
put token "$TOKEN"

# LLM.CFG of the image: server mode, every bring-up step on the console
cat > "$OUT/llm.cfg" <<CFG
mode=server
model=MODEL.BIN
port=$HTTP_PORT
token=$TOKEN
name=qwen3-0.6b
trace=1
CFG

git -C "$REPO" archive --format=tar.gz HEAD > "$OUT/src.tgz"
aws s3 cp "$OUT/src.tgz" "$S3/$RUN/src.tgz"
aws s3 cp "$OUT/llm.cfg" "$S3/$RUN/llm.cfg"
echo "run $RUN: source at $S3/$RUN/ (commit $(git -C "$REPO" rev-parse --short HEAD))"
