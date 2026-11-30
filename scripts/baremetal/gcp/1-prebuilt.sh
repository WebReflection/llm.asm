#!/bin/sh
# 1-prebuilt.sh DISK.img -- a disk image built elsewhere (make
# baremetal-image-a64, docs/BAREMETAL.md) becomes the run's image: packed as
# Compute Engine imports one (pack.py), uploaded, and made an arm64 UEFI
# image with the gVNIC feature. No helper instance. Needs python3.
#   TOKEN=...          the token= of the image's LLM.CFG, for 5-http-test.sh
#   EXPECTED=file      what the Linux binary prints for PROMPT / MAX_TOKENS
#                      with the same model; without it 5-http-test.sh only
#                      asks for an answer (the echo engine has no model)
#   MODEL_NAME=id      the model id /v1/models should report (not checked if empty)
. "$(dirname "$0")/config.sh"
IMG=${1:?usage: 1-prebuilt.sh DISK.img}
[ -f "$IMG" ] || { echo "no such image: $IMG" >&2; exit 1; }
if [ -n "$(get image)" ]; then
	echo "run $RUN already has an image: ./6-cleanup.sh --keep-bucket, then this script, for a new one" >&2; exit 1
fi
if [ -z "$RUN" ]; then
	RUN=$(date -u +%Y%m%d-%H%M%S)
	put run "$RUN"
	GS="gs://$BUCKET/$PREFIX/$RUN"
	NAME="llm-asm-bm-$RUN"
	LABELS="rig=llm-asm-baremetal,run=$RUN"
fi
put token "${TOKEN:-}"
put model-name "${MODEL_NAME:-}"
rm -f "$OUT/expected.txt"
if [ -n "${EXPECTED:-}" ]; then cp "$EXPECTED" "$OUT/expected.txt"; fi

python3 "$HERE/pack.py" "$IMG" "$OUT/image.tar.gz"
ensure_bucket
gcloud storage cp "$OUT/image.tar.gz" "$GS/image.tar.gz"
rm -f "$OUT/image.tar.gz"
make_image "$GS/image.tar.gz"
echo "image $NAME from $IMG (run $RUN)"
