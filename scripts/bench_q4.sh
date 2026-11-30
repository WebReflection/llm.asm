#!/bin/sh
# bench_q4.sh -- decode throughput of Q8_0 vs Q4_0 vs Q4_K .asmbin models on
# one machine (Graviton, Apple silicon Linux VM, x86), per Q4 kernel and thread
# count, optionally interleaved with llama.cpp's llama-bench on GGUF files of
# the same model (Q4_K_M, Q4_0, Q8_0). Same shape as bench_compare.sh: every
# configuration runs once per round, rounds are interleaved, medians reported.
#
# Needs only POSIX sh, awk and coreutils. Settings are environment variables:
#
#   MODELS    "label=path label=path ..." (required), e.g.
#             "q8_0=models/qwen3-1.7b-q8_0.asmbin q4_0=models/qwen3-1.7b-q4_0.asmbin
#              q4_k=models/qwen3-1.7b-q4_k.asmbin"
#   ENGINE    engine binary (default build/a64/asm-llm; build/asm-llm on x86)
#   Q4_KERNELS  Q4 kernels to compare on models with Q4 tensors (.asmbin v3):
#             "auto" = the engine's own choice, or names for --q4-kernel
#             (default "auto q4r1 q4il"; use "auto" for the x86 engine and for
#             builds without run-time selection)
#   KERNEL    optional Q8 kernel forced in every run (--kernel NAME); default:
#             the engine's choice
#   THREADS   thread sweep (default "1 2 4 8 16 32 64"), capped at the CPU count
#             unless OVERSUB=1
#   ROUNDS    rounds (default 5)        NGEN  generated tokens per run (default 64)
#   PROMPT    fixed prompt (default: as bench_compare.sh)
#   RUN       runner prefix for the engine (default none)
#   LLAMA_BENCH, GGUFS   optional: llama-bench binary and "label=path ..." GGUF
#             files (e.g. "gguf-q4_k_m=... gguf-q4_0=... gguf-q8_0=..."), run as
#             llama-bench -m GGUF -ngl 0 -p 0 -n NGEN -r 1 -t N
#   LOAD      1 (default) = also measure, per configuration, a short run (8
#             tokens) at the first thread count: wall seconds, and peak RSS as
#             the largest VmHWM seen in /proc/<pid>/status while it runs
#             (polled; no /usr/bin/time, whose %M unit differs between GNU and
#             busybox). 0 = skip
#   MICRO     path of q8_bench of the run-time selection build
#             (build/a64/rt/q8_bench): also run the kernel micro-benchmark,
#             one thread, formats v2 / q4_0 / q4_k, kernels q4r1 / q4il, on a
#             matrix that fits in L2 and on one far larger than the cache
#             (MICRO_K, default 2048; MICRO_SECONDS, default 3)
#   OUT       output directory (default build/bench-q4/<UTC timestamp>)
#
# Output: OUT/summary.txt (also printed), OUT/summary.csv, OUT/runs.csv,
# OUT/load.csv, OUT/micro.txt, OUT/logs/. Decode tok/s comes from the engine's
# statistics line; the kernel names it prints (kernel=, q4=) are recorded.
# The output of the greedy runs is hashed per configuration: all kernels and
# thread counts of one model must print the same text (checked, WARNING if not).

set -u

MODELS=${MODELS:-}
ENGINE=${ENGINE:-build/a64/asm-llm}
Q4_KERNELS=${Q4_KERNELS:-"auto q4r1 q4il"}
KERNEL=${KERNEL:-}
THREADS=${THREADS:-"1 2 4 8 16 32 64"}
ROUNDS=${ROUNDS:-5}
NGEN=${NGEN:-64}
PROMPT=${PROMPT:-"Explain the difference between L1, L2, and L3 CPU caches and why cache locality matters."}
RUN=${RUN:-}
LLAMA_BENCH=${LLAMA_BENCH:-}
GGUFS=${GGUFS:-}
OVERSUB=${OVERSUB:-0}
MICRO=${MICRO:-}
MICRO_K=${MICRO_K:-2048}
MICRO_SECONDS=${MICRO_SECONDS:-3}
OUT=${OUT:-build/bench-q4/$(date -u +%Y%m%dT%H%M%SZ)}
LOAD=${LOAD:-1}

die() { echo "bench_q4: $*" >&2; exit 1; }

[ -n "$MODELS" ] || die "MODELS=\"label=path ...\" is required"
[ -x "$ENGINE" ] || die "engine binary $ENGINE not found or not executable (build it first)"
case $ROUNDS in ''|*[!0-9]*|0) die "ROUNDS must be a positive integer";; esac
case $NGEN in ''|*[!0-9]*|0) die "NGEN must be a positive integer";; esac
if [ -n "$LLAMA_BENCH$GGUFS" ]; then
    [ -n "$LLAMA_BENCH" ] && [ -n "$GGUFS" ] || die "set both LLAMA_BENCH and GGUFS"
    [ -x "$LLAMA_BENCH" ] || die "LLAMA_BENCH=$LLAMA_BENCH is not executable"
fi
mkdir -p "$OUT/logs" || die "cannot create $OUT"

# .asmbin version (header byte 4): 3 = Q4 tensors possible
asmbin_version() { od -An -tu1 -j4 -N1 "$1" 2>/dev/null | tr -d ' \n'; }

# configurations: lines "label<TAB>model<TAB>extra engine args"
CONF=$OUT/configs.tsv
: > "$CONF"
for lm in $MODELS; do
    label=${lm%%=*}; path=${lm#*=}
    [ "$label" != "$lm" ] || die "MODELS entry '$lm' is not label=path"
    [ -r "$path" ] || die "cannot read model $path"
    base=${KERNEL:+--kernel $KERNEL}
    if [ "$(asmbin_version "$path")" = 3 ]; then
        for k in $Q4_KERNELS; do
            if [ "$k" = auto ]; then
                printf '%s\t%s\t%s\n' "$label" "$path" "$base" >> "$CONF"
            else
                printf '%s\t%s\t%s\n' "$label/$k" "$path" "$base --q4-kernel $k" >> "$CONF"
            fi
        done
    else
        printf '%s\t%s\t%s\n' "$label" "$path" "$base" >> "$CONF"
    fi
done
GCONF=$OUT/ggufs.tsv
: > "$GCONF"
for lm in $GGUFS; do
    label=${lm%%=*}; path=${lm#*=}
    [ "$label" != "$lm" ] || die "GGUFS entry '$lm' is not label=path"
    [ -r "$path" ] || die "cannot read GGUF $path"
    printf '%s\t%s\n' "$label" "$path" >> "$GCONF"
done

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
safe() { echo "$1" | tr '/ ' '__'; }

LOAD_START=$(loadavg)
DATE_START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
RUNS=$OUT/runs.csv
echo "engine,config,threads,round,decode_tps,prefill_tps,prompt_tokens,gen_tokens,kernel,q4_kernel,stdout_cksum,exit" > "$RUNS"

run_engine() { # label model extra t round
    f=$OUT/logs/$(safe "$1")-t$4-r$5
    # shellcheck disable=SC2086
    $RUN "$ENGINE" -m "$2" $3 -p "$PROMPT" -n "$NGEN" -t "$4" > "$f.stdout" 2> "$f.stderr"
    rc=$?
    ck=$(cksum < "$f.stdout" | cut -d' ' -f1)
    awk -v m="$1" -v t="$4" -v r="$5" -v rc="$rc" -v ck="$ck" '
        /^\[asm-llm\] prefill: / { pn = $3; sub(/^\(/, "", $8); pt = $8 }
        /^\[asm-llm\] decode : / {
            gn = $4; sub(/^\(/, "", $9); dt = $9
            k = ""; q = ""
            if (match($0, /kernel=[a-z0-9]+/)) k = substr($0, RSTART + 7, RLENGTH - 7)
            if (match($0, /q4=[a-z0-9]+/)) q = substr($0, RSTART + 3, RLENGTH - 3)
        }
        END {
            printf "asm-llm,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", m, t, r, (dt == "" ? "NA" : dt),
                (pt == "" ? "NA" : pt), (pn == "" ? "NA" : pn), (gn == "" ? "NA" : gn), k, q, ck, rc
        }' "$f.stderr" >> "$RUNS"
}

run_llama() { # label gguf t round
    f=$OUT/logs/$(safe "$1")-t$3-r$4
    "$LLAMA_BENCH" -m "$2" -ngl 0 -p 0 -n "$NGEN" -r 1 -t "$3" -o csv > "$f.csv" 2> "$f.stderr"
    rc=$?
    awk -v m="$1" -v t="$3" -v r="$4" -v rc="$rc" -v ngen="$NGEN" '
        function parse(line,   n, i, c, q, f) {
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
        END { printf "llama.cpp,%s,%s,%s,%s,NA,0,%s,,,,%s\n", m, t, r, (ts == "" ? "NA" : ts), ngen, rc }' "$f.csv" >> "$RUNS"
}

show() { tail -n 1 "$RUNS" | awk -F, '{printf "round %s  t=%-3s %-22s decode %s tok/s\n", $4, $3, $2, $5}'; }

# ---- load cost: wall time and peak RSS (VmHWM, kB) of a short run ----
now() { # seconds, with a fraction where date supports %N
    n=$(date +%s.%N 2>/dev/null)
    case $n in *N*|'') date +%s ;; *) echo "$n" ;; esac
}
LOADCSV=$OUT/load.csv
echo "config,threads,wall_s,peak_rss_kb,model_bytes" > "$LOADCSV"
if [ "$LOAD" = 1 ]; then
    t1=${SWEEP%% *}
    while IFS='	' read -r l m x; do
        f=$OUT/logs/load-$(safe "$l")
        t0=$(now)
        # shellcheck disable=SC2086
        $RUN "$ENGINE" -m "$m" $x -p "Hi" -n 8 -t "$t1" > /dev/null 2> "$f.stderr" < /dev/null &
        pid=$!
        hwm=0
        while kill -0 "$pid" 2>/dev/null; do
            v=$(awk '/^VmHWM:/ { print $2 }' "/proc/$pid/status" 2>/dev/null)
            [ -n "$v" ] && [ "$v" -gt "$hwm" ] && hwm=$v
            sleep 0.02 2>/dev/null || sleep 1
        done
        wait "$pid"
        t2=$(now)
        sz=$(wc -c < "$m" | tr -d ' ')
        awk -v l="$l" -v t="$t1" -v sz="$sz" -v a="$t0" -v b="$t2" -v h="$hwm" \
            'BEGIN { printf "%s,%s,%.2f,%s,%s\n", l, t, b - a, h, sz }' >> "$LOADCSV"
    done < "$CONF"
fi

# ---- throughput sweep ----
r=1
while [ "$r" -le "$ROUNDS" ]; do
    for t in $SWEEP; do
        while IFS='	' read -r l m x; do
            run_engine "$l" "$m" "$x" "$t" "$r"; show
        done < "$CONF"
        while IFS='	' read -r l g; do
            run_llama "$l" "$g" "$t" "$r"; show
        done < "$GCONF"
    done
    r=$((r + 1))
done

# ---- kernel micro-benchmark (one thread) ----
if [ -n "$MICRO" ]; then
    [ -x "$MICRO" ] || die "MICRO=$MICRO is not executable (make build/a64/rt/q8_bench)"
    {
        echo "q8_bench, one thread, K=$MICRO_K, ${MICRO_SECONDS}s per line; rows chosen for about 1 MiB (in cache)"
        echo "and about 512 MiB of Q8 weights (from DRAM); GB/s counts the file-layout bytes of the format"
        small=$(( 1048576 / (MICRO_K + MICRO_K / 16) ))
        big=$(( 536870912 / (MICRO_K + MICRO_K / 16) ))
        for rows in $small $big; do
            # shellcheck disable=SC2086
            $RUN "$MICRO" "$MICRO_K" "$rows" "${MICRO_SECONDS}s" v2
            for fmt in q4_0 q4_k; do
                for k in q4r1 q4il; do
                    # shellcheck disable=SC2086
                    $RUN "$MICRO" "$MICRO_K" "$rows" "${MICRO_SECONDS}s" $fmt $k
                done
            done
        done
    } > "$OUT/micro.txt" 2>&1
fi

LOAD_END=$(loadavg)
DATE_END=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# ---- summary ----
SUMMARY=$OUT/summary.csv
awk -F, 'NR > 1 && $5 != "NA" { print $2 "\t" $3 "\t" $5 }' "$RUNS" | sort -t '	' -k1,1 -k2,2n -k3,3g |
awk -F'\t' '
    function flush(   med) {
        if (cnt == 0) return
        med = (cnt % 2) ? v[(cnt + 1) / 2] : (v[cnt / 2] + v[cnt / 2 + 1]) / 2
        printf "%s,%s,%d,%.2f,%.2f,%.2f\n", key_m, key_t, cnt, med, v[1], v[cnt]
        cnt = 0
    }
    { if ($1 != key_m || $2 != key_t) { flush(); key_m = $1; key_t = $2 } v[++cnt] = $3 }
    END { flush() }' > "$SUMMARY.tmp"
{ echo "config,threads,runs,median_tps,min_tps,max_tps"; cat "$SUMMARY.tmp"; } > "$SUMMARY"
rm -f "$SUMMARY.tmp"

CONFIGS=$(cut -f1 "$CONF" | tr '\n' ' ')$(cut -f1 "$GCONF" | tr '\n' ' ')
FIRST=$(head -n 1 "$CONF" | cut -f1)
FAILED=$(awk -F, 'NR > 1 && ($12 != 0 || $5 == "NA") { n++ } END { print n + 0 }' "$RUNS")
# every run of one model (config label up to "/") must print the same text
MISMATCH=$(awk -F, 'NR > 1 && $1 == "asm-llm" && $12 == 0 {
        m = $2; sub(/\/.*/, "", m)
        if (!(m in ck)) ck[m] = $11; else if (ck[m] != $11) bad[m] = 1
    } END { for (m in bad) printf "%s ", m }' "$RUNS")

{
    echo "asm-llm Q8_0 / Q4_0 / Q4_K decode benchmark"
    echo "date        $DATE_START .. $DATE_END"
    echo "host        $(uname -n 2>/dev/null) $(uname -m) kernel $(uname -r)"
    echo "cpu         $(cpu_model), $NCPU CPUs online"
    echo "load avg    start $LOAD_START   end $LOAD_END"
    echo "engine      $ENGINE${RUN:+ (via $RUN)}${KERNEL:+, --kernel $KERNEL}"
    while IFS='	' read -r l m x; do
        k=$(awk -F, -v l="$l" '$2 == l && $9 != "" { printf "kernel=%s%s", $9, ($10 == "" ? "" : " q4=" $10); exit }' "$RUNS")
        echo "config      $l: $m ($(wc -c < "$m" | tr -d ' ') bytes)${x:+ [$x]}${k:+ -> $k}"
    done < "$CONF"
    while IFS='	' read -r l g; do
        echo "llama.cpp   $l: $LLAMA_BENCH -m $g -ngl 0 -p 0 -n $NGEN -r 1 -t N"
    done < "$GCONF"
    echo "method      greedy, $NGEN generated tokens, $ROUNDS rounds, threads: $SWEEP"
    [ "$FAILED" -gt 0 ] && echo "WARNING     $FAILED run(s) failed or had no statistics line (see $OUT/logs)"
    [ -n "$MISMATCH" ] && echo "WARNING     output text differs between kernels or thread counts for: $MISMATCH"
    [ -z "$MISMATCH" ] && echo "output      identical text for every kernel and thread count of each model"
    echo
    echo "decode tok/s, median over rounds (ratio to $FIRST at the same thread count)"
    printf '%8s' threads
    for m in $CONFIGS; do printf '  %-20s' "$m"; done
    echo
    for t in $SWEEP; do
        printf '%8s' "$t"
        base=$(awk -F, -v m="$FIRST" -v t="$t" '$1 == m && $2 == t { print $4 }' "$SUMMARY")
        for m in $CONFIGS; do
            c=$(awk -F, -v m="$m" -v t="$t" -v b="${base:-0}" '$1 == m && $2 == t {
                    if (b + 0 > 0) printf "%.2f (x%.2f)", $4, $4 / b; else printf "%.2f", $4 }' "$SUMMARY")
            printf '  %-20s' "${c:--}"
        done
        echo
    done
    if [ "$LOAD" = 1 ]; then
        echo
        echo "load cost: 8-token run at -t ${SWEEP%% *} (wall seconds; peak RSS = largest VmHWM polled, 0 = not seen; file size)"
        awk -F, 'NR > 1 { printf "  %-22s %7.2f s  %9.1f MB RSS  %9.1f MB file\n", $1, $3, $4 / 1024, $5 / 1048576 }' "$LOADCSV"
    fi
    if [ -n "$MICRO" ]; then
        echo
        cat "$OUT/micro.txt"
    fi
    echo
    echo "files       $OUT/summary.txt summary.csv runs.csv load.csv logs/"
} | tee "$OUT/summary.txt"

[ "$FAILED" -eq 0 ] && [ -z "$MISMATCH" ]
