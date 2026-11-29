#!/bin/sh
# test_a64_native.sh -- run every AArch64 test suite natively on an aarch64
# host from a golden tarball made on x86 (make golden-pack), without
# recording anything. Called by `make test-a64-native GOLDEN=<tarball>`.
#
#   scripts/test_a64_native.sh <tarball> [suite ...]
#
# Unpacks the tarball into build/golden-native/ (once per tarball checksum),
# then runs each suite as `make <target> A64_PREFIX= A64_RUN=` with the
# unpacked kernel goldens, e2e recordings and models, and prints one line per
# suite: PASS, FAIL (log path) or SKIP (reason). Exit status 1 if any suite
# failed. Logs: build/native-logs/<suite>.log.
#
# Not run natively: anything that needs qemu (-strace traces of
# set_mempolicy, `-cpu neoverse-n1` to hide i8mm): those checks print SKIP
# inside their suites. On a CPU without i8mm (Graviton2) the il8mmla kernel
# and the smmla tunable builds cannot run and are left out (SKIP line).
set -u
MAKE=${MAKE:-make}
tarball=${1:?usage: test_a64_native.sh <golden tarball> [suite ...]}
shift
ALL="kernels cpus e2e fast rt numa tune repack-e2e tp-stress worker rss server bigfile export"
suites=${*:-$ALL}

if [ "$(uname -m)" != aarch64 ]; then
	echo "test-a64-native: aarch64 host only (this is $(uname -m))"; exit 2
fi
[ -f "$tarball" ] || { echo "test-a64-native: no such tarball: $tarball"; exit 2; }

root=$(pwd)
# Without HOME (cloud-init) go has no build cache directory.
if [ -z "${HOME:-}" ] && [ -z "${GOCACHE:-}" ]; then
	GOCACHE=$root/build/gocache; export GOCACHE
fi
dest=$root/build/golden-native
logs=$root/build/native-logs
sum=$(cksum < "$tarball" | tr ' ' -)
if [ "$(cat "$dest/.tarball" 2>/dev/null)" != "$sum" ]; then
	rm -rf "$dest"; mkdir -p "$dest"
	tar xzf "$tarball" -C "$dest" || { echo "test-a64-native: cannot unpack $tarball"; exit 2; }
	echo "$sum" > "$dest/.tarball"
fi
for d in golden golden-e2e golden-rss; do
	[ -d "$dest/$d" ] || { echo "test-a64-native: $tarball has no $d/ (make golden-pack on x86)"; exit 2; }
done
mkdir -p "$logs"

vars="A64_PREFIX= A64_RUN= GOLDEN=$dest/golden GOLDEN_E2E=$dest/golden-e2e GOLDEN_RSS=$dest/golden-rss"
noi8mm=""
if ! grep -qw i8mm /proc/cpuinfo 2>/dev/null; then
	noi8mm=1
	echo "SKIP  il8mmla kernel and smmla tunables (CPU without i8mm)"
	vars="$vars RT_KERNELS=r1legacy\ r1none\ r2pf512\ il16sdot"
fi

fails=0
for s in $suites; do
	case $s in
	kernels)    t=test-kernels-a64 ;;
	cpus)       t=test-cpus-a64 ;;
	e2e)        t=test-e2e-a64 ;;
	fast)       t=test-fast-a64 ;;
	rt)         t=test-rt-a64 ;;
	numa)       t=test-numa-a64 ;;
	tune)       t=test-tune-a64 ;;
	repack-e2e) t=test-repack-e2e-a64 ;;
	tp-stress)  t=test-tp-stress-a64-all ;;
	worker)     t=test-worker-a64 ;;
	rss)        t=test-rss-a64 ;;
	bigfile)    t=test-bigfile ;;
	export)     t=test-export
	            if ! git -C "$root" rev-parse --git-dir >/dev/null 2>&1; then
	                echo "SKIP  export (not a git checkout: the reference exporter comes from git)"; continue
	            fi ;;
	server)     t=test-server
	            if ! command -v "${GO:-go}" >/dev/null 2>&1; then
	                echo "SKIP  server (no Go toolchain)"; continue
	            fi ;;
	*) echo "FAIL  $s (unknown suite; one of: $ALL)"; fails=$((fails + 1)); continue ;;
	esac
	extra=""
	if [ -n "$noi8mm" ]; then
		case $s in
		tune)       extra="TUNE_TESTS=\"$(${MAKE} -s print-TUNE_TESTS | tr ' ' '\n' | grep -v mmla | tr '\n' ' ')\"" ;;
		repack-e2e) extra="REPACK_E2E=\"$(${MAKE} -s print-REPACK_E2E | tr ' ' '\n' | grep -v mmla | tr '\n' ' ')\"" ;;
		esac
	fi
	start=$(date +%s)
	if eval "$MAKE --no-print-directory $t $vars $extra" > "$logs/$s.log" 2>&1; then
		r=PASS
	else
		r=FAIL; fails=$((fails + 1))
	fi
	n=$(grep -c '^SKIP' "$logs/$s.log")
	note=""; [ "$n" -gt 0 ] && note=" ($n SKIP lines)"
	[ $r = FAIL ] && note="$note log: $logs/$s.log"
	printf '%s  %-11s %5ss%s\n' $r "$s" $(( $(date +%s) - start )) "$note"
done
[ $fails -eq 0 ] && { echo "test-a64-native: all suites passed"; exit 0; }
echo "test-a64-native: $fails suite(s) failed"; exit 1
