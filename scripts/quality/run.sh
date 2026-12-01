#!/bin/bash
# run.sh -- the whole quality comparison on this machine: build llama.cpp at
# the pinned tag and this engine, fetch the text and the model files, run
# quality.py on every file, write results.json and results.md.
#
#   scripts/quality/run.sh            on an arm64 Linux host (the EC2 instance: userdata.sh calls it)
#
# Environment (defaults.sh has what is measured):
#   WORK=/var/tmp/quality   builds, downloads, logs; results in $WORK/out
#   SCRATCH=                logits files (GBs per model); default /dev/shm/quality when it has 8 GiB free, else $WORK
#   MODEL_SRC=              a directory, or s3://bucket/prefix (aws s3 cp; a fetched file is deleted after its run)
#   LLAMA_PERPLEXITY=       a built llama-perplexity: nothing is cloned or built
#   WIKI_FILE=              a local wiki.test.raw: nothing is downloaded (the checksum is still checked)
#   ENGINE_RUN=             prefix for the engine binaries (an emulator); FAST_BIN=, EXACT_BIN=: built engines
#   LLAMA_ARGS=             more llama-perplexity arguments, e.g. "-b 512" (one chunk per batch: less memory)
#   INSTALL_DEPS=1          dnf install what is needed first (Amazon Linux 2023)
#   META=                   one more line for the report (instance type, ...)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
. "$HERE/defaults.sh"
: "${WORK:=/var/tmp/quality}"
: "${MODEL_SRC:?set MODEL_SRC: a directory or an s3:// prefix holding the GGUF files}"
: "${ENGINE_RUN:=}"
: "${META:=}"
mkdir -p "$WORK/out" "$WORK/models"
OUT="$WORK/out"
if [ -z "${SCRATCH:-}" ]; then
	SCRATCH="$WORK/scratch"
	if [ -d /dev/shm ] && [ "$(df -Pk /dev/shm | awk 'NR == 2 {print $4}')" -gt 8388608 ]; then SCRATCH=/dev/shm/quality; fi
fi
mkdir -p "$SCRATCH"
T0=$(date +%s)
say() { echo "== $(( $(date +%s) - T0 )) s: $*"; }

if [ "${INSTALL_DEPS:-0}" = 1 ]; then
	dnf install -y binutils make gcc gcc-c++ cmake git tar gzip unzip python3 python3-numpy
fi

# ---- llama.cpp at the pinned tag: llama-perplexity only ----
if [ -z "${LLAMA_PERPLEXITY:-}" ]; then
	L="$WORK/llama.cpp"
	if [ ! -x "$L/build/bin/llama-perplexity" ]; then
		say "llama.cpp $LLAMA_TAG"
		rm -rf "$L"
		git clone --quiet --depth 1 --branch "$LLAMA_TAG" "$LLAMA_REPO" "$L"
		GOT=$(git -C "$L" rev-parse HEAD)
		[ "$GOT" = "$LLAMA_COMMIT" ] || { echo "llama.cpp $LLAMA_TAG is $GOT, expected $LLAMA_COMMIT" >&2; exit 1; }
		cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
			-DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
			> "$OUT/llama-cmake.log" 2>&1
		cmake --build "$L/build" --target llama-perplexity -j "$(nproc)" > "$OUT/llama-build.log" 2>&1
	fi
	LLAMA_PERPLEXITY="$L/build/bin/llama-perplexity"
fi

# ---- this engine, both builds ----
if [ -z "${FAST_BIN:-}" ] || [ -z "${EXACT_BIN:-}" ]; then
	say "engine"
	make -C "$REPO" inference-a64-exact inference-a64-fast > "$OUT/engine-build.log" 2>&1
	FAST_BIN="$REPO/build/a64/fast/asm-llm"
	EXACT_BIN="$REPO/build/a64/exact/asm-llm"
fi

# ---- the text ----
if [ -z "${WIKI_FILE:-}" ]; then
	WIKI_FILE="$WORK/wikitext-2-raw/wiki.test.raw"
	if [ ! -f "$WIKI_FILE" ]; then
		say "text"
		curl -fsSL --retry 3 -o "$WORK/wikitext-2-raw-v1.zip" "$WIKI_URL"
		unzip -o -q "$WORK/wikitext-2-raw-v1.zip" wikitext-2-raw/wiki.test.raw -d "$WORK"
	fi
fi
echo "$WIKI_SHA256  $WIKI_FILE" | sha256sum -c - >/dev/null || { echo "$WIKI_FILE: not the expected wiki.test.raw (sha256)" >&2; exit 1; }

# ---- every model file ----
LA=()
for x in ${LLAMA_ARGS:-}; do LA+=("--llama-arg=$x"); done
DONE=""
for M in $MODELS; do
	say "$M"
	FILE=""; FETCHED=0
	case "$MODEL_SRC" in
	s3://*)
		if aws s3 cp --only-show-errors "$MODEL_SRC/$M" "$WORK/models/$M" 2> "$OUT/$M.fetch.log"; then FILE="$WORK/models/$M"; FETCHED=1; fi;;
	*)
		[ -f "$MODEL_SRC/$M" ] && FILE="$MODEL_SRC/$M";;
	esac
	if [ -z "$FILE" ]; then
		printf '{"model": "%s", "errors": ["not found in the model source"]}\n' "$M" > "$OUT/$M.json"
		DONE="$DONE $OUT/$M.json"
		continue
	fi
	python3 "$HERE/quality.py" run --gguf "$FILE" --text "$WIKI_FILE" --llama-perplexity "$LLAMA_PERPLEXITY" \
		--fast "$FAST_BIN" --exact "$EXACT_BIN" --work "$SCRATCH" --out "$OUT/$M.json" \
		--ctx "$CTX" --tokens "$N_TOKENS" --exact-chunks "$EXACT_CHUNKS" --cross-chunks "$CROSS_CHUNKS" \
		--budget "$BUDGET_S" --threads "$THREADS" --run "$ENGINE_RUN" ${LA[@]+"${LA[@]}"} > "$OUT/$M.log" 2>&1 \
		|| echo "$M: quality.py failed, see $OUT/$M.log"
	[ -f "$OUT/$M.json" ] || printf '{"model": "%s", "errors": ["quality.py wrote no result"]}\n' "$M" > "$OUT/$M.json"
	cp "$SCRATCH"/*.log "$OUT/" 2>/dev/null || true
	rm -f "$SCRATCH"/*.log
	[ "$FETCHED" = 1 ] && rm -f "$FILE"
	DONE="$DONE $OUT/$M.json"
done

# ---- report ----
CPU=$(awk -F': ' '/^model name|^CPU part/ {print $2; exit}' /proc/cpuinfo 2>/dev/null || true)
SRC=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || cat "$REPO/.quality-commit" 2>/dev/null || echo unknown)
META_JSON=$(python3 - "$LLAMA_TAG" "$LLAMA_COMMIT" "$SRC" "$(uname -m)" "$(nproc)" "$CPU" "$N_TOKENS" "$CTX" "$ENGINE_RUN" "$META" <<'PY'
import json, sys
k = ["llama.cpp", "llama.cpp commit", "engine source", "machine", "CPUs", "CPU", "tokens asked", "context", "engine run under", "note"]
print(json.dumps({a: b for a, b in zip(k, sys.argv[1:]) if b}))
PY
)
# shellcheck disable=SC2086
python3 "$HERE/quality.py" report --json "$OUT/results.json" --md "$OUT/results.md" --meta "$META_JSON" $DONE
say "done: $OUT/results.md"
