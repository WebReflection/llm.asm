#!/usr/bin/env bash
# ============================================================================
# scripts/verify_real_model.sh -- run a real Qwen3 model through one engine
# and print hashes that can be compared across machines (x86 vs ARM, exact vs
# exact, fast vs fast), plus the generated token ids.
#
#   scripts/verify_real_model.sh -e ENGINE -m MODEL.asmbin [-d HF_DIR] [options]
#
#   -e ENGINE   asm-llm binary (build/asm-llm on x86, build/a64/exact/asm-llm or
#               build/a64/asm-llm on ARM)
#   -m MODEL    .asmbin file; exported from -d first if it does not exist (or -f)
#   -d HF_DIR   Hugging Face directory (config.json, tokenizer.json and
#               model.safetensors or model-0000N-of-0000M.safetensors shards)
#   -f          re-export even if MODEL exists
#   -s DTYPE    exporter scale dtype: fp16 (v2, default) or fp32 (v1)
#   -q ARGS     extra exporter arguments, e.g. "--quant q4_k" or
#               "--quant q4_k --imatrix scripts/imatrix/qwen3-1.7b.npz" (.asmbin v3)
#   -t LIST     thread counts (default "1 8")
#   -n N        tokens to generate per prompt (default 64)
#   -x ARGS     extra engine arguments (e.g. "--kernel il16sdot", "--q4-kernel q4il",
#               "--numa-interleave=1")
#   -o DIR      output directory (default: verify-<model>-<engine>-<host>)
#   -r REF      reference JSON (a results.json from another machine, or one
#               written by hand: {"prompts":[{"id":"p1","gen_tokens":[...]}]}):
#               compare the first -N generated token ids of every prompt
#   -L URL      llama.cpp server (llama-server -m model.gguf --temp 0 ...):
#               feed it the engine's prompt token ids (POST /completion with
#               n_predict, temperature 0, return_tokens) and compare the first
#               -N generated ids. Different quantization: early agreement is
#               expected, an exact match over all tokens is not.
#   -N N        number of leading token ids to compare (default 16)
#
# Output: one line per prompt and thread count with the sha256 of stdout and
# the generated ids; "threads agree" when every -t gives the same bytes; a
# FINGERPRINT line (sha256 over the stdout hash and token ids of every
# prompt) to compare between machines; DIR/results.json (usable as -r
# elsewhere); DIR/*.out and DIR/*.err.
# Exit status: 0 if all runs succeeded, threads agree and every comparison
# passed; 1 otherwise.
#
# Requires bash, python3 (for the JSON and the llama.cpp request), sha256sum.
# Run a fast build (default) and an exact build (A64_EXACT=1 / the x86 engine)
# separately: only exact builds are byte-identical across architectures; fast
# ARM builds are byte-identical with each other on every ARM machine.
# ============================================================================
set -euo pipefail

ENGINE= MODEL= HFDIR= FORCE=0 SCALE=fp16 THREADS="1 8" NGEN=64 EXTRA= OUT= REF= LLAMA= NCMP=16 QARGS=
while getopts "e:m:d:fs:q:t:n:x:o:r:L:N:h" o; do
    case "$o" in
        e) ENGINE=$OPTARG ;; m) MODEL=$OPTARG ;; d) HFDIR=$OPTARG ;; f) FORCE=1 ;;
        s) SCALE=$OPTARG ;; q) QARGS=$OPTARG ;; t) THREADS=$OPTARG ;; n) NGEN=$OPTARG ;; x) EXTRA=$OPTARG ;;
        o) OUT=$OPTARG ;; r) REF=$OPTARG ;; L) LLAMA=$OPTARG ;; N) NCMP=$OPTARG ;;
        *) sed -n '2,48p' "$0"; exit 2 ;;
    esac
done
[ -n "$ENGINE" ] && [ -n "$MODEL" ] || { sed -n '2,48p' "$0"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)

if [ ! -f "$MODEL" ] || [ "$FORCE" = 1 ]; then
    [ -n "$HFDIR" ] || { echo "error: $MODEL does not exist and no -d HF_DIR to export from" >&2; exit 2; }
    echo "== export $HFDIR -> $MODEL ($SCALE${QARGS:+, $QARGS})"
    if [ -x /usr/bin/time ]; then
        /usr/bin/time -v python3 "$HERE/export_weights.py" --model-dir "$HFDIR" --out "$MODEL" \
            --scale-dtype "$SCALE" $QARGS 2> "$MODEL.export-time.txt"
        grep -E "Maximum resident|Elapsed \(wall" "$MODEL.export-time.txt" || true
    else
        python3 "$HERE/export_weights.py" --model-dir "$HFDIR" --out "$MODEL" --scale-dtype "$SCALE" $QARGS
    fi
fi
[ -f "$MODEL" ] || { echo "error: no model $MODEL" >&2; exit 2; }

host=$(uname -m)-$(hostname -s 2>/dev/null || echo host)
OUT=${OUT:-verify-$(basename "$MODEL" .asmbin)-$(basename "$ENGINE")-$host}
mkdir -p "$OUT"
model_sha=$(sha256sum "$MODEL" | cut -d' ' -f1)
echo "== model  $MODEL  $(stat -c %s "$MODEL") bytes  sha256 $model_sha"
echo "== engine $ENGINE  $(sha256sum "$ENGINE" | cut -d' ' -f1)  extra args: ${EXTRA:-none}"
echo "== host   $(uname -srm), $(nproc) CPUs"

# Fixed prompts (id|text). Do not change: hashes are compared across machines.
PROMPTS=(
    "p1|Explain how a CPU cache works in 3 concise sentences."
    "p2|What is the capital of France? Answer in one word."
    "p3|Write a Python function that returns the n-th Fibonacci number."
    "p4|Traduis en français : « The weather is nice today. » Then say it in 日本語."
    "p5|List the planets of the solar system in order from the Sun, separated by commas."
)

status=0
results="$OUT/results.tsv"
: > "$results"
fp_input=""
for entry in "${PROMPTS[@]}"; do
    id=${entry%%|*}; text=${entry#*|}
    first_sha=
    for t in $THREADS; do
        base="$OUT/$id-t$t"
        # shellcheck disable=SC2086
        if ! "$ENGINE" -m "$MODEL" -p "$text" -n "$NGEN" -t "$t" --print-tokens $EXTRA > "$base.out" 2> "$base.err"; then
            echo "FAIL $id -t $t: engine exited with status $?"; status=1; continue
        fi
        sha=$(sha256sum < "$base.out" | cut -d' ' -f1)
        gen=$(grep -a '^GEN_TOKENS:' "$base.err" | head -1 | cut -d: -f2)
        ptok=$(grep -a '^PROMPT_TOKENS:' "$base.err" | head -1 | cut -d: -f2)
        speed=$(grep -a 'decode :' "$base.err" | sed 's/.*(\(.*\) tok\/s.*/\1/' || true)
        printf '%s t=%-3s stdout_sha256=%s decode=%s tok/s\n     gen_tokens=%s\n' "$id" "$t" "$sha" "$speed" "$gen"
        printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$t" "$sha" "$ptok" "$gen" >> "$results"
        if [ -z "$first_sha" ]; then
            first_sha=$sha; fp_input="$fp_input$id:$sha:$gen;"
        elif [ "$sha" != "$first_sha" ]; then
            echo "FAIL $id: -t $t output differs from -t ${THREADS%% *}"; status=1
        fi
    done
done
echo "== threads agree: $([ $status = 0 ] && echo yes || echo NO)"
fingerprint=$(printf '%s' "$fp_input" | sha256sum | cut -d' ' -f1)
echo "FINGERPRINT $fingerprint  (model $model_sha, $NGEN tokens, extra '${EXTRA}')"

python3 - "$results" "$OUT/results.json" "$model_sha" "$NGEN" "$fingerprint" "$EXTRA" "$REF" "$LLAMA" "$NCMP" <<'PY' || status=1
import json, sys, urllib.request
tsv, out, msha, ngen, fp, extra, ref, llama, ncmp = sys.argv[1:]
ncmp = int(ncmp)
prompts = {}
for line in open(tsv):
    pid, t, sha, ptok, gen = line.rstrip("\n").split("\t")
    p = prompts.setdefault(pid, dict(id=pid, prompt_tokens=[int(x) for x in ptok.split(",") if x],
                                      gen_tokens=[int(x) for x in gen.split(",") if x], stdout_sha256={}))
    p["stdout_sha256"][t] = sha
res = dict(model_sha256=msha, n_gen=int(ngen), extra_args=extra, fingerprint=fp, prompts=list(prompts.values()))
json.dump(res, open(out, "w"), indent=1)
print(f"== wrote {out}")
bad = 0

def compare(label, mine, theirs):
    global bad
    n = min(ncmp, len(mine), len(theirs))
    same = 0
    while same < n and mine[same] == theirs[same]:
        same += 1
    ok = same == n and n > 0
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {label}: first {n} ids " +
          ("match" if ok else f"diverge at index {same} (engine {mine[same:same+3]} vs ref {theirs[same:same+3]})"))

if ref:
    r = json.load(open(ref))
    rp = {p["id"]: p for p in r["prompts"]}
    for p in res["prompts"]:
        if p["id"] in rp:
            compare(f"{p['id']} vs {ref}", p["gen_tokens"], rp[p["id"]]["gen_tokens"])
            if "stdout_sha256" in rp[p["id"]] and r.get("n_gen") == res["n_gen"]:
                a = p["stdout_sha256"].get("1"); b = rp[p["id"]]["stdout_sha256"].get("1")
                if a and b:
                    print(f"     stdout at -t 1: {'identical' if a == b else 'different'}")
if llama:
    for p in res["prompts"]:
        body = json.dumps(dict(prompt=p["prompt_tokens"], n_predict=max(ncmp, 1), temperature=0, top_k=1,
                               cache_prompt=False, return_tokens=True, samplers=["top_k"])).encode()
        req = urllib.request.Request(llama.rstrip("/") + "/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as f:
            toks = json.load(f).get("tokens") or []
        compare(f"{p['id']} vs llama.cpp", p["gen_tokens"], toks)
sys.exit(1 if bad else 0)
PY
exit $status
