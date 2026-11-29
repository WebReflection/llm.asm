#!/bin/sh
# bench_compare.sh -- decode throughput sweep for the AArch64 asm-llm engine,
# optionally interleaved with llama.cpp's llama-bench on the same machine.
#
# Needs only POSIX sh, awk and coreutils (Amazon Linux 2023, plain containers).
# Every setting is an environment variable (make bench-a64 passes them through):
#
#   MODEL     .asmbin model (required)
#   ENGINE    engine binary (default build/a64/asm-llm)
#   MODE      label for ENGINE's build mode, e.g. fast-v15 or exact (default "default")
#   VARIANTS  bench several builds in one go instead of ENGINE: space-separated
#             kernel variant numbers (build/a64/var/asm-llm-vN), "exact"
#             (build/a64/exact/asm-llm) or "fast" (build/a64/fast/asm-llm)
#   BUILD_DIR where VARIANTS binaries live (default build/a64)
#   THREADS   thread sweep (default "1 2 4 8 16 32 64"), capped at the CPU count
#             unless OVERSUB=1
#   ROUNDS    rounds per thread count (default 5)
#   NGEN      generated tokens per run (default 64)
#   PROMPT    fixed prompt (default: the README methodology prompt, 34 tokens with
#             the chat template)
#   RUN       runner prefix for the engine, e.g. "qemu-aarch64 -cpu max" (default none)
#   LLAMA_BENCH, GGUF   optional comparison: llama-bench -m GGUF -ngl 0 -p 0 -n NGEN
#             -r 1 -t N, run right after the engine at every thread count of
#             every round, so both see the same machine state
#   OUT       output directory (default build/bench/<UTC timestamp>)
#
# Output: OUT/summary.txt (table, also printed), OUT/summary.csv (per engine
# and thread count), OUT/runs.csv (every run), OUT/logs/ (raw stderr / output).
# Decode tok/s is taken from the engine's own statistics line
# "[asm-llm] decode : N tok in MS ms (TPS tok/s, threads=T)", and from
# llama-bench's avg_ts column (CSV output).

set -u

MODEL=${MODEL:-}
ENGINE=${ENGINE:-build/a64/asm-llm}
MODE=${MODE:-default}
VARIANTS=${VARIANTS:-}
BUILD_DIR=${BUILD_DIR:-build/a64}
THREADS=${THREADS:-"1 2 4 8 16 32 64"}
ROUNDS=${ROUNDS:-5}
NGEN=${NGEN:-64}
PROMPT=${PROMPT:-"Explain the difference between L1, L2, and L3 CPU caches and why cache locality matters."}
RUN=${RUN:-}
LLAMA_BENCH=${LLAMA_BENCH:-}
GGUF=${GGUF:-}
OVERSUB=${OVERSUB:-0}
OUT=${OUT:-build/bench/$(date -u +%Y%m%dT%H%M%SZ)}

die() { echo "bench_compare: $*" >&2; exit 1; }

[ -n "$MODEL" ] || die "MODEL=<path to .asmbin> is required"
[ -r "$MODEL" ] || die "cannot read MODEL=$MODEL"
case $ROUNDS in ''|*[!0-9]*|0) die "ROUNDS must be a positive integer";; esac
case $NGEN in ''|*[!0-9]*|0) die "NGEN must be a positive integer";; esac
if [ -n "$LLAMA_BENCH$GGUF" ]; then
    [ -n "$LLAMA_BENCH" ] && [ -n "$GGUF" ] || die "set both LLAMA_BENCH and GGUF"
    [ -x "$LLAMA_BENCH" ] || die "LLAMA_BENCH=$LLAMA_BENCH is not executable"
    [ -r "$GGUF" ] || die "cannot read GGUF=$GGUF"
fi

# engines: lines "label<TAB>binary"
ENGINES=$OUT/engines.tsv
mkdir -p "$OUT/logs" || die "cannot create $OUT"
: > "$ENGINES"
if [ -n "$VARIANTS" ]; then
    for v in $VARIANTS; do
        case $v in
            exact) b=$BUILD_DIR/exact/asm-llm; l=exact ;;
            fast)  b=$BUILD_DIR/fast/asm-llm; l=fast ;;
            *[!0-9]*|'') die "VARIANTS entry '$v' is not a number, exact or fast" ;;
            *)     b=$BUILD_DIR/var/asm-llm-v$v; l=fast-v$v ;;
        esac
        printf '%s\t%s\n' "$l" "$b" >> "$ENGINES"
    done
else
    printf '%s\t%s\n' "$MODE" "$ENGINE" >> "$ENGINES"
fi
while IFS='	' read -r l b; do
    [ -x "$b" ] || die "engine binary $b ($l) not found or not executable (build it first)"
done < "$ENGINES"

# thread sweep, capped at the CPU count unless OVERSUB=1
NCPU=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
SWEEP=
for t in $THREADS; do
    case $t in ''|*[!0-9]*|0) die "THREADS entry '$t' is not a positive integer";; esac
    if [ "$OVERSUB" != 1 ] && [ "$t" -gt "$NCPU" ]; then continue; fi
    SWEEP="$SWEEP $t"
done
SWEEP=${SWEEP# }
[ -n "$SWEEP" ] || die "no thread count left after capping at $NCPU CPUs (OVERSUB=1 to keep them)"

cpu_model() {
    m=$(awk -F': *' '/^(model name|Model name|Hardware)[ \t]*:/ {print $2; exit}' /proc/cpuinfo 2>/dev/null)
    if [ -z "$m" ] && command -v lscpu >/dev/null 2>&1; then
        m=$(lscpu 2>/dev/null | awk -F': *' '/^Model name/ {print $2; exit}')
    fi
    if [ -z "$m" ]; then
        m=$(awk -F': *' '/^CPU implementer/ {i=$2} /^CPU part/ {p=$2} END {if (i != "") print "implementer " i " part " p}' /proc/cpuinfo 2>/dev/null)
    fi
    echo "${m:-unknown}"
}
loadavg() { cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || uptime; }

LOAD_START=$(loadavg)
DATE_START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
RUNS=$OUT/runs.csv
echo "engine,mode,threads,round,decode_tps,prefill_tps,prompt_tokens,gen_tokens,exit" > "$RUNS"

# one engine run -> one CSV line
run_engine() { # label bin t round
    log=$OUT/logs/$1-t$3-r$4.stderr
    # shellcheck disable=SC2086
    $RUN "$2" -m "$MODEL" -p "$PROMPT" -n "$NGEN" -t "$3" > "$OUT/logs/$1-t$3-r$4.stdout" 2> "$log"
    rc=$?
    awk -v e=asm-llm -v m="$1" -v t="$3" -v r="$4" -v rc="$rc" '
        /^\[asm-llm\] prefill: / { pn = $3; sub(/^\(/, "", $8); pt = $8 }
        /^\[asm-llm\] decode : / { gn = $4; sub(/^\(/, "", $9); dt = $9 }
        END {
            if (dt == "") { dt = "NA"; pt = (pt == "" ? "NA" : pt) }
            printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n", e, m, t, r, dt, pt, (pn == "" ? "NA" : pn), (gn == "" ? "NA" : gn), rc
        }' "$log" >> "$RUNS"
}

# one llama-bench run -> one CSV line (avg_ts from its CSV output)
run_llama() { # t round
    log=$OUT/logs/llama-t$1-r$2.csv
    "$LLAMA_BENCH" -m "$GGUF" -ngl 0 -p 0 -n "$NGEN" -r 1 -t "$1" -o csv > "$log" 2> "$OUT/logs/llama-t$1-r$2.stderr"
    rc=$?
    awk -v t="$1" -v r="$2" -v rc="$rc" -v ngen="$NGEN" '
        function parse(line,   n, i, c, q, f) {   # CSV with "quoted, fields"
            n = 0; f = ""; q = 0
            for (i = 1; i <= length(line); i++) {
                c = substr(line, i, 1)
                if (c == "\"") q = !q
                else if (c == "," && !q) { F[++n] = f; f = "" }
                else f = f c
            }
            F[++n] = f
            return n
        }
        { sub(/\r$/, "") }
        !hdr { n = parse($0); for (i = 1; i <= n; i++) H[F[i]] = i; hdr = 1; next }
        { n = parse($0); if (("avg_ts" in H) && F[H["avg_ts"]] != "") ts = F[H["avg_ts"]] }
        END { printf "llama.cpp,llama-bench,%s,%s,%s,NA,0,%s,%s\n", t, r, (ts == "" ? "NA" : ts), ngen, rc }' "$log" >> "$RUNS"
}

r=1
while [ "$r" -le "$ROUNDS" ]; do
    for t in $SWEEP; do
        while IFS='	' read -r l b; do
            run_engine "$l" "$b" "$t" "$r"
            tail -n 1 "$RUNS" | awk -F, '{printf "round %s  t=%-3s %-12s decode %s tok/s\n", $4, $3, $2, $5}'
        done < "$ENGINES"
        if [ -n "$LLAMA_BENCH" ]; then
            run_llama "$t" "$r"
            tail -n 1 "$RUNS" | awk -F, '{printf "round %s  t=%-3s %-12s decode %s tok/s\n", $4, $3, $2, $5}'
        fi
    done
    r=$((r + 1))
done

LOAD_END=$(loadavg)
DATE_END=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# ---- summary: median and min-max per (mode, threads); headline columns ----
SUMMARY=$OUT/summary.csv
awk -F, 'NR > 1 && $5 != "NA" { print $2 "\t" $3 "\t" $5 }' "$RUNS" | sort -t '	' -k1,1 -k2,2n -k3,3g |
awk -F'\t' '
    function flush(   i, med) {
        if (cnt == 0) return
        med = (cnt % 2) ? v[(cnt + 1) / 2] : (v[cnt / 2] + v[cnt / 2 + 1]) / 2
        printf "%s,%s,%d,%.2f,%.2f,%.2f\n", key_m, key_t, cnt, med, v[1], v[cnt]
        cnt = 0
    }
    { if ($1 != key_m || $2 != key_t) { flush(); key_m = $1; key_t = $2 } v[++cnt] = $3 }
    END { flush() }' > "$SUMMARY.tmp"
{ echo "mode,threads,runs,median_tps,min_tps,max_tps"; cat "$SUMMARY.tmp"; } > "$SUMMARY"
rm -f "$SUMMARY.tmp"

MODES=$(cut -f1 "$ENGINES" | tr '\n' ' ')
[ -n "$LLAMA_BENCH" ] && MODES="$MODES llama-bench"
FAILED=$(awk -F, 'NR > 1 && ($9 != 0 || $5 == "NA") { n++ } END { print n + 0 }' "$RUNS")
SHORT=$(awk -F, -v ngen="$NGEN" 'NR > 1 && $1 == "asm-llm" && $8 != "NA" && $8 + 0 < ngen { n++ } END { print n + 0 }' "$RUNS")

{
    echo "asm-llm decode benchmark"
    echo "date        $DATE_START .. $DATE_END"
    echo "host        $(uname -n 2>/dev/null) $(uname -m) kernel $(uname -r)"
    echo "cpu         $(cpu_model), $NCPU CPUs online"
    echo "load avg    start $LOAD_START   end $LOAD_END"
    echo "model       $MODEL"
    while IFS='	' read -r l b; do echo "engine      $l: $b${RUN:+ (via $RUN)}"; done < "$ENGINES"
    [ -n "$LLAMA_BENCH" ] && echo "comparison  $LLAMA_BENCH -m $GGUF -ngl 0 -p 0 -n $NGEN -r 1 -t N"
    echo "method      greedy, $NGEN generated tokens, $ROUNDS rounds, threads: $SWEEP"
    printf 'prompt      %s tokens (prefill): %s\n' \
        "$(awk -F, 'NR > 1 && $1 == "asm-llm" && $7 != "NA" { print $7; exit }' "$RUNS")" "$PROMPT"
    [ "$FAILED" -gt 0 ] && echo "WARNING     $FAILED run(s) failed or had no statistics line (see $OUT/logs)"
    [ "$SHORT" -gt 0 ] && echo "WARNING     $SHORT engine run(s) stopped before $NGEN tokens (EOS); their tok/s covers fewer tokens"
    echo
    echo "decode tok/s, median (min-max) over rounds"
    printf '%8s' threads
    for m in $MODES; do printf '  %-24s' "$m"; done
    echo
    for t in $SWEEP; do
        printf '%8s' "$t"
        for m in $MODES; do
            c=$(awk -F, -v m="$m" -v t="$t" '$1 == m && $2 == t { printf "%.2f (%.2f-%.2f)", $4, $5, $6 }' "$SUMMARY")
            printf '  %-24s' "${c:--}"
        done
        echo
    done
    echo
    echo "headline (median tok/s)"
    printf '  %-14s %12s %12s %20s\n' mode "1 thread" "16 threads" "max (threads)"
    for m in $MODES; do
        awk -F, -v m="$m" '
            $1 == m { if ($2 == 1) one = $4; if ($2 == 16) six = $4; if ($4 + 0 > best + 0) { best = $4; bt = $2 } }
            END {
                printf "  %-14s %12s %12s %20s\n", m, (one == "" ? "-" : sprintf("%.2f", one)),
                    (six == "" ? "-" : sprintf("%.2f", six)), (bt == "" ? "-" : sprintf("%.2f (%s)", best, bt))
            }' "$SUMMARY"
    done
    echo
    echo "files       $OUT/summary.txt summary.csv runs.csv logs/"
} | tee "$OUT/summary.txt"

[ "$FAILED" -eq 0 ]
