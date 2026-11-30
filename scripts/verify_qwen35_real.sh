#!/usr/bin/env bash
# ============================================================================
# scripts/verify_qwen35_real.sh -- check an engine on the real Qwen3.5-2B
# weights: export (.asmbin v3), the exported file against the Hugging Face
# tensors, the golden token ids of scripts/qwen35/golden_2b.json (Hugging Face
# float32 reference), and the cross-machine hashes of verify_real_model.sh.
#
#   scripts/verify_qwen35_real.sh -e ENGINE -m MODEL.asmbin [-d HF_DIR] [options]
#
#   -e ENGINE   build/a64/exact/asm-llm or build/a64/asm-llm (ARM),
#               build/asm-llm-qwen35 (x86: make inference MODEL_ARCH=qwen35)
#   -m MODEL    .asmbin v3 file; exported from -d first if it does not exist (or -f)
#   -d HF_DIR   Hugging Face directory of Qwen/Qwen3.5-2B (config.json,
#               tokenizer.json, tokenizer_config.json, model.safetensors or shards)
#   -f          re-export even if MODEL exists
#   -s DTYPE    block scale dtype: fp16 (default) or fp32
#   -V          with -d: also run verify_export_qwen35.py (every tensor of the
#               file against the Hugging Face weights; needs a single
#               safetensors file and ~8 GB of RAM)
#   -t LIST     thread counts (default "1 8")
#   -n N        tokens per prompt for the hash part (default 64)
#   -x ARGS     extra engine arguments (e.g. "--kernel il16sdot")
#   -o DIR      output directory
#   -r REF      results.json of another machine (passed to verify_real_model.sh)
#   -G FILE     golden file (default scripts/qwen35/golden_2b.json); for a
#               synthetic model: ref_asmbin.py --golden-out writes one
#   -S          skip the hash part (golden checks only)
#
# Golden checks (think off, greedy), each a PASS / FAIL line:
#   1. file size: 2,015,746,176 bytes for fp16 scales and --max-seq-len 4096
#      (scripts/ASMBIN_V3.md); the sha256 is printed for comparing machines
#   2. PROMPT_TOKENS of -p "<the golden user text>" == golden prompt_token_ids
#      (tokenizer and chat template)
#   3. GEN_TOKENS == golden generated_token_ids up to the first EOS, and the
#      engine stops there
#   4. the first token is the golden top-1; the engine's logits of the golden
#      top-5 ids are printed next to the float32 values (Q8_0 weights: equal
#      order is expected, equal values are not)
#   5. the 16 golden ids, each predicted from the golden tokens before it
#      (--tokens ... -n 1; the golden run ignored EOS, so the ids after the
#      first EOS are checked this way). A step fails when the engine picks
#      another id.
#   6. every thread count in -t gives the same stdout
# Then verify_real_model.sh prints the hashes and the FINGERPRINT line.
# Exit status 0 only if everything passed.
#
# Requires bash, python3 (+ numpy for the export and for check 4), sha256sum.
# ============================================================================
set -euo pipefail

ENGINE= MODEL= HFDIR= FORCE=0 SCALE=fp16 VERIFY=0 THREADS="1 8" NGEN=64 EXTRA= OUT= REF= GOLD= SKIPHASH=0
while getopts "e:m:d:fs:Vt:n:x:o:r:G:Sh" o; do
    case "$o" in
        e) ENGINE=$OPTARG ;; m) MODEL=$OPTARG ;; d) HFDIR=$OPTARG ;; f) FORCE=1 ;; s) SCALE=$OPTARG ;;
        V) VERIFY=1 ;; t) THREADS=$OPTARG ;; n) NGEN=$OPTARG ;; x) EXTRA=$OPTARG ;; o) OUT=$OPTARG ;;
        r) REF=$OPTARG ;; G) GOLD=$OPTARG ;; S) SKIPHASH=1 ;;
        *) sed -n '2,46p' "$0"; exit 2 ;;
    esac
done
[ -n "$ENGINE" ] && [ -n "$MODEL" ] || { sed -n '2,46p' "$0"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
DEFAULT_GOLD=$HERE/qwen35/golden_2b.json
GOLD=${GOLD:-$DEFAULT_GOLD}
[ -f "$GOLD" ] || { echo "error: no golden file $GOLD" >&2; exit 2; }

if [ ! -f "$MODEL" ] || [ "$FORCE" = 1 ]; then
    [ -n "$HFDIR" ] || { echo "error: $MODEL does not exist and no -d HF_DIR to export from" >&2; exit 2; }
    echo "== export $HFDIR -> $MODEL ($SCALE)"
    python3 "$HERE/export_weights.py" --model-dir "$HFDIR" --out "$MODEL" --scale-dtype "$SCALE"
fi
[ -f "$MODEL" ] || { echo "error: no model $MODEL" >&2; exit 2; }

host=$(uname -m)-$(hostname -s 2>/dev/null || echo host)
OUT=${OUT:-verify-$(basename "$MODEL" .asmbin)-$(basename "$ENGINE")-$host}
mkdir -p "$OUT"
status=0
size=$(stat -c %s "$MODEL")
model_sha=$(sha256sum "$MODEL" | cut -d' ' -f1)
echo "== model  $MODEL  $size bytes  sha256 $model_sha"
echo "== engine $ENGINE  $(sha256sum "$ENGINE" | cut -d' ' -f1)  extra args: ${EXTRA:-none}"
if [ "$GOLD" != "$DEFAULT_GOLD" ]; then
    echo "SKIP 1 file size (not the Qwen3.5-2B golden file)"
elif [ "$SCALE" = fp16 ]; then
    if [ "$size" = 2015746176 ]; then echo "PASS 1 file size 2,015,746,176 bytes (ASMBIN_V3.md)"
    else echo "FAIL 1 file size $size, ASMBIN_V3.md gives 2,015,746,176 for Qwen3.5-2B (fp16 scales, max_seq_len 4096)"; status=1; fi
else
    echo "SKIP 1 file size (ASMBIN_V3.md gives the fp16 size only)"
fi

if [ "$VERIFY" = 1 ]; then
    [ -n "$HFDIR" ] || { echo "error: -V needs -d HF_DIR" >&2; exit 2; }
    echo "== verify_export_qwen35.py (file against the Hugging Face tensors)"
    if python3 "$HERE/verify_export_qwen35.py" --model-dir "$HFDIR" --asmbin "$MODEL" > "$OUT/verify_export.log" 2>&1; then
        echo "PASS exported tensors match the Hugging Face weights ($OUT/verify_export.log)"
    else
        echo "FAIL verify_export_qwen35.py, see $OUT/verify_export.log"; status=1
    fi
fi

first_t=${THREADS%% *}
python3 - "$GOLD" "$ENGINE" "$MODEL" "$OUT" "$THREADS" "$EXTRA" <<'PY' || status=1
import json, re, shlex, struct, subprocess, sys
gold, engine, model, out, threads, extra = sys.argv[1:]
g = json.load(open(gold))
want_prompt = g["prompt_token_ids"]
want_all = g["generated_token_ids"]
n_eos = g["first_eos_index_in_generated"]
text = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", g["prompt_text"], re.S).group(1)
extra = shlex.split(extra)
bad = 0

def check(n, ok, msg):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {n} {msg}")

def run(args, tag):
    r = subprocess.run([engine, "-m", model, "--print-tokens"] + args + extra, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    open(f"{out}/golden-{tag}.out", "wb").write(r.stdout)
    open(f"{out}/golden-{tag}.err", "wb").write(r.stderr)
    err = r.stderr.decode("utf-8", "replace")
    def line(key):
        for l in err.splitlines():
            if l.startswith(key):
                return [int(x) for x in l[len(key):].split(",") if x]
        return None
    return r, line("PROMPT_TOKENS:"), line("GEN_TOKENS:")

ts = threads.split()
outs = {}
for t in ts:
    dump = f"{out}/golden-logits-t{t}.bin"
    r, ptok, gtok = run(["-p", text, "-n", str(len(want_all)), "-t", t, "--dump-logits", dump], f"t{t}")
    outs[t] = r.stdout
    if r.returncode != 0:
        check(2, False, f"-t {t}: engine exited with status {r.returncode}: {r.stderr[-300:]!r}")
        continue
    if t != ts[0]:
        continue
    check(2, ptok == want_prompt, f"prompt token ids ({len(want_prompt)} ids)" if ptok == want_prompt
          else f"prompt token ids: engine {ptok}, golden {want_prompt}")
    check(3, gtok == want_all[:n_eos], f"generated ids up to the first EOS: {gtok}" if gtok == want_all[:n_eos]
          else f"generated ids: engine {gtok}, golden {want_all[:n_eos]} then EOS")
    try:
        import numpy as np
        lg = np.fromfile(dump, dtype="<f4")
        with open(model, "rb") as f:
            limit = struct.unpack_from("<I", f.read(256), 212)[0] or lg.size
        top = [int(i) for i in np.argsort(-lg[:limit])[:5]]
        gt = g["first_position_top5"]
        check(4, top[0] == gt[0]["id"], f"first token: engine top-5 {top}, golden top-5 {[r['id'] for r in gt]}")
        for r in gt:
            print(f"       id {r['id']:>6} {r['token']!r:>12}: float32 {r['logit']:9.4f}  engine {float(lg[r['id']]):9.4f}"
                  f"  diff {float(lg[r['id']]) - r['logit']:+.4f}")
    except ImportError:
        print("SKIP 4 logits of the first position (numpy not installed)")

# 5. each golden id from the golden tokens before it (argmax of the dumped
# logits over the ids below the header's sampling limit: an EOS id is not
# printed in GEN_TOKENS, so the logits are read instead)
try:
    import numpy as np
    with open(model, "rb") as f:
        limit = struct.unpack_from("<I", f.read(256), 212)[0]
    wrong = []
    for k in range(len(want_all)):
        toks = want_prompt + want_all[:k]
        dump = f"{out}/golden-step.bin"
        r, _, _ = run(["--tokens", ",".join(map(str, toks)), "-n", "1", "-t", ts[-1], "--dump-logits", dump],
                      f"step{k}")
        if r.returncode != 0:
            wrong.append((k, f"exit {r.returncode}", want_all[k]))
            continue
        lg = np.fromfile(dump, dtype="<f4")
        got = int(np.argmax(lg[:limit or lg.size]))
        if got != want_all[k]:
            wrong.append((k, got, want_all[k]))
    check(5, not wrong, f"{len(want_all)} golden ids, each from the golden tokens before it" if not wrong
          else "steps that differ (step, engine, golden): " + str(wrong))
except ImportError:
    print("SKIP 5 golden ids step by step (numpy not installed)")
same = all(outs.get(t) == outs.get(ts[0]) for t in ts)
check(6, same and len(outs) == len(ts), f"same stdout at -t {' '.join(ts)}")
sys.exit(1 if bad else 0)
PY

if [ "$SKIPHASH" = 0 ]; then
    echo "== hashes (verify_real_model.sh)"
    args=(-e "$ENGINE" -m "$MODEL" -t "$THREADS" -n "$NGEN" -o "$OUT/hashes")
    [ -n "$EXTRA" ] && args+=(-x "$EXTRA")
    [ -n "$REF" ] && args+=(-r "$REF")
    bash "$HERE/verify_real_model.sh" "${args[@]}" || status=1
fi
echo "== $([ $status = 0 ] && echo "ALL PASS" || echo "FAILED")"
exit $status
