#!/bin/sh
# 1-run.sh [TYPE] -- the quality comparison against llama.cpp on one EC2
# instance (default c7g.4xlarge): upload the checked-out tree, launch the
# instance with userdata.sh, wait for it, fetch results.md / results.json
# and the logs into out/<run>/, terminate the instance. Run on the
# workstation. What is measured: defaults.sh; docs/TESTING.md, "Quality
# against llama.cpp".
#
#   KEEP=1      leave the instance running at the end (2-cleanup.sh terminates it)
#   WAIT_MIN=   minutes to wait for the instance; default: the models' budgets plus 40
. "$(dirname "$0")/config.sh"
TYPE=${1:-c7g.4xlarge}
[ -z "$(get instance)" ] || { echo "an instance of an earlier run is recorded ($(get instance)): run 2-cleanup.sh first" >&2; exit 1; }

RUN=$(date -u +%Y%m%d-%H%M%S)
put run "$RUN"
D="$OUT/$RUN"
mkdir -p "$D"
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)

# the model files must be there before an instance is paid for
MISSING=""
for M in $MODELS; do
	aws s3 ls "s3://$BUCKET/$MODEL_PREFIX/$M" >/dev/null 2>&1 || MISSING="$MISSING $M"
done
[ -z "$MISSING" ] || { echo "not in s3://$BUCKET/$MODEL_PREFIX/:$MISSING" >&2; echo "upload them, or set MODELS to the files that are there" >&2; exit 1; }

git -C "$REPO" archive --format=tar.gz HEAD > "$D/src.tgz"
aws s3 cp --only-show-errors "$D/src.tgz" "$S3/$RUN/src.tgz"
sed -e "s|@RUN@|$RUN|g" -e "s|@BUCKET@|$BUCKET|g" -e "s|@QPREFIX@|$QPREFIX|g" -e "s|@MODEL_PREFIX@|$MODEL_PREFIX|g" \
    -e "s|@COMMIT@|$COMMIT|g" -e "s|@TYPE@|$TYPE|g" -e "s|@MAX_HOURS@|$MAX_HOURS|g" -e "s|@MODELS@|$MODELS|g" \
    -e "s|@LLAMA_REPO@|$LLAMA_REPO|g" -e "s|@LLAMA_TAG@|$LLAMA_TAG|g" -e "s|@LLAMA_COMMIT@|$LLAMA_COMMIT|g" \
    -e "s|@WIKI_URL@|$WIKI_URL|g" -e "s|@WIKI_SHA256@|$WIKI_SHA256|g" -e "s|@N_TOKENS@|$N_TOKENS|g" -e "s|@CTX@|$CTX|g" \
    -e "s|@EXACT_CHUNKS@|$EXACT_CHUNKS|g" -e "s|@CROSS_CHUNKS@|$CROSS_CHUNKS|g" -e "s|@BUDGET_S@|$BUDGET_S|g" \
    -e "s|@THREADS@|$THREADS|g" "$HERE/userdata.sh" > "$D/userdata.sh"

"$LAUNCH" "$TYPE" arm64 "$D/userdata.sh" | tee "$D/launch.txt"
ID=$(grep -o 'i-[0-9a-f]\{8,\}' "$D/launch.txt" | head -1)
[ -n "$ID" ] || { echo "no instance id in the launch script's output" >&2; exit 1; }
put instance "$ID"
put instance-started "$(date -u +%s)"
echo "run $RUN: $TYPE $ID, source $COMMIT, results at $S3/$RUN/"

stop() {
	if [ "${KEEP:-0}" = 1 ]; then echo "kept $ID (2-cleanup.sh terminates it)"; return; fi
	aws ec2 terminate-instances --instance-ids "$ID" >/dev/null && del instance
	echo "terminated $ID after about $(( ($(date -u +%s) - $(get instance-started)) / 60 + 1 )) minutes"
	del instance-started
}
trap 'stop' EXIT
trap 'exit 1' INT TERM

NM=$(echo $MODELS | wc -w)
: "${WAIT_MIN:=$(( NM * BUDGET_S / 60 + 40 ))}"
i=0; SEEN=0; ST=""
while :; do
	ST=$(aws s3 cp "$S3/$RUN/status" - 2>/dev/null || true)
	if aws s3 cp --only-show-errors "$S3/$RUN/instance.log" "$D/instance.log" 2>/dev/null; then
		N=$(grep -c '^== ' "$D/instance.log" || true)
		[ "$N" -le "$SEEN" ] || { grep '^== ' "$D/instance.log" | tail -n $((N - SEEN)); SEEN=$N; }
	fi
	[ "$ST" = done ] || [ "$ST" = failed ] && break
	i=$((i + 1)); [ "$i" -le $((WAIT_MIN * 2)) ] || { ST=timeout; break; }
	sleep 30
done
aws s3 cp --recursive --only-show-errors "$S3/$RUN/out" "$D" || true
aws s3 cp --only-show-errors "$S3/$RUN/instance.log" "$D/instance.log" || true
if [ "$ST" != done ]; then
	echo "run $RUN: $ST; log: $D/instance.log" >&2
	exit 1
fi
cat "$D/results.md"
echo "results: $D/results.md, $D/results.json; per-model logs beside them"
