#!/bin/sh
# 7-coldstart.sh TYPE [N] -- cold start of the bare-metal AMI on instance
# type TYPE, measured from this machine, N times each (default 3):
#   launch    run-instances -> running -> /healthz -> first chat completion
#   restart   stop, start-instances -> running -> /healthz -> first completion;
#             the stop is a plain stop-instances, timed, and forced only if the
#             instance is not stopped after STOP_TIMEOUT seconds (default 120)
#   reboot    on the same instance: reboot-instances -> gone -> /healthz again
#   bench     N completions of 256 tokens against a running instance
# For every stop and reboot the row says what the image was asked and did
# (its /v1/internal/power/event answer) and which "power:" lines its console
# showed; the console text goes to out/stop-console-TYPE.txt.
# Appends to out/coldstart.csv and prints the medians. Every instance it
# starts is terminated before it returns. Needs 2-make-ami.sh to have run.
. "$(dirname "$0")/config.sh"
need ami 2-make-ami.sh
TYPE=${1:?usage: 7-coldstart.sh INSTANCE_TYPE [N]}
N=${2:-3}
CSV="$OUT/coldstart.csv"
SG=$(ensure_sg)
TOKEN=$(get token)
export TOKEN

python3 "$HERE/coldstart.py" launch --label baremetal --type "$TYPE" --ami "$(get ami)" --sg "$SG" \
    --port "$HTTP_PORT" --prompt "$PROMPT" --tokens "$MAX_TOKENS" -n "$N" --csv "$CSV" \
    --tag "llm-asm-baremetal-$RUN"
python3 "$HERE/coldstart.py" restart --label baremetal --type "$TYPE" --ami "$(get ami)" --sg "$SG" \
    --port "$HTTP_PORT" --prompt "$PROMPT" --tokens "$MAX_TOKENS" -n "$N" --csv "$CSV" \
    --stop-timeout "${STOP_TIMEOUT:-120}" --console-out "$OUT/stop-console-$TYPE.txt" \
    --reboots "${REBOOTS:-$N}" \
    --tag "llm-asm-baremetal-$RUN"

# throughput: one more instance, N requests of 256 generated tokens
"$HERE/3-launch.sh" "$TYPE"
URL="http://$(get ip):$HTTP_PORT"
python3 "$HERE/coldstart.py" url --label baremetal --type "$TYPE" --url "$URL" --csv "$OUT/coldstart-warmup.csv" \
    --prompt "$PROMPT" --tokens 8
python3 "$HERE/coldstart.py" bench --label baremetal --type "$TYPE" --url "$URL" --prompt "$PROMPT" \
    --tokens 256 -n "$N" --csv "$CSV"
curl -sS -m 10 -H "Authorization: Bearer $TOKEN" "$URL/v1/internal/boot" > "$OUT/boot-$TYPE.json" || true
aws ec2 terminate-instances --instance-ids "$(get instance)" >/dev/null
del instance
del ip
del instance-started
python3 "$HERE/summary.py" "$CSV"
echo "image's own figures: $OUT/boot-$TYPE.json"
echo "console around each stop and reboot: $OUT/stop-console-$TYPE.txt"
