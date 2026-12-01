#!/bin/sh
# fetch-weights.sh [--dry-run] ROW -- get the model file of a row for a
# release build, from pinned sources only. Prints the path as WEIGHTS=...
# (and appends it to $GITHUB_ENV in a workflow).
#
# What it can do today:
#   qwen3-0.6b-q8_0, qwen3-1.7b-q8_0
#       scripts/ci_fetch_model.sh: the Hugging Face checkpoint at a pinned
#       revision with pinned SHA-256 sums, exported with this tree's exporter.
#   gguf rows
#       one file from the row's GGUF repository, only with all three pins:
#       EXTRA_REVISION (commit of that repository), GGUF_SHA256, and
#       GGUF_FILE if the name is not <Model>-<QUANT>.gguf.
# Every other row (Q4_K exports, Qwen3-4B, Qwen3.5, Kev) has no pinned
# recipe yet: export it by hand (docs/MODELS.md) and pass WEIGHTS=file to
# build-push.sh / raw-image.sh. The script says so and exits with status 3.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: fetch-weights.sh [--dry-run] ROW"
row "$1"
: "${HF_ENDPOINT:=https://huggingface.co}"

done_with() {
	say "WEIGHTS=$1"
	if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ENV:-}" ]; then say "WEIGHTS=$1" >> "$GITHUB_ENV"; fi
	exit 0
}

case "$R_KIND:$ROW" in
export:qwen3-0.6b-q8_0|export:qwen3-1.7b-q8_0)
	SIZE=${R_MODEL#qwen3-}
	run bash "$REPO/scripts/ci_fetch_model.sh" "$SIZE"
	done_with "$REPO/models/qwen3-$SIZE-q8_0.asmbin" ;;
gguf:*)
	: "${EXTRA_UPSTREAM:=$R_EXTRA}"
	need_var EXTRA_REVISION "the commit of $EXTRA_UPSTREAM the file is taken from (not a branch name)"
	need_var GGUF_SHA256 "the sha256 the file must have"
	case $EXTRA_REVISION in main|master) die "EXTRA_REVISION is a commit id, not a branch" ;; esac
	if [ -z "${GGUF_FILE:-}" ]; then
		_m=${EXTRA_UPSTREAM##*/}
		GGUF_FILE="${_m%-GGUF}-$(printf '%s' "$R_QUANT" | tr 'a-z' 'A-Z').gguf"
	fi
	need_tool curl
	DEST="$WORK/weights/$GGUF_FILE"
	URL="$HF_ENDPOINT/$EXTRA_UPSTREAM/resolve/$EXTRA_REVISION/$GGUF_FILE"
	if [ -z "$DRY_RUN" ]; then
		mkdir -p "$WORK/weights"
		if [ ! -f "$DEST" ] || [ "$(sha256_of "$DEST")" != "$GGUF_SHA256" ]; then
			curl -fsSL --retry 5 --retry-delay 5 -o "$DEST.part" "$URL"
			GOT=$(sha256_of "$DEST.part")
			[ "$GOT" = "$GGUF_SHA256" ] || die "$URL: sha256 is $GOT, expected $GGUF_SHA256"
			mv "$DEST.part" "$DEST"
		fi
	else
		say "+ curl -fsSL --retry 5 -o $DEST $URL   # then check sha256 $GGUF_SHA256"
	fi
	done_with "$DEST" ;;
*)
	say "fetch-weights: row $ROW ($R_KIND, $R_UPSTREAM${R_EXTRA:+ + $R_EXTRA}) has no pinned recipe." >&2
	say "Export the file by hand (docs/MODELS.md) and pass WEIGHTS=file." >&2
	exit 3 ;;
esac
