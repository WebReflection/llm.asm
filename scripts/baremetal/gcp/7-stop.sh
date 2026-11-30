#!/bin/sh
# 7-stop.sh -- the stop request: stop the instance, time it, keep what the
# console said, start it again and wait for /healthz. Compute Engine sends
# the guest an ACPI soft-off signal and forces the stop when the guest has
# not powered off after its shutdown period. Shows whether the image saw the
# signal ("power: stop requested" on the console) and how long each took.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
INST=$(get instance)
URL="http://$(get ip):$HTTP_PORT"
F="$OUT/stop-console-$INST.txt"

t0=$(date +%s)
gcloud compute instances stop "$INST" --zone "$ZONE"
t1=$(date +%s)
gcloud compute instances get-serial-port-output "$INST" --zone "$ZONE" --port 1 > "$F" 2>/dev/null || true
echo "stop took $((t1 - t0)) s (status $(gcloud compute instances describe "$INST" --zone "$ZONE" --format='value(status)'))"
if grep -aq 'power: stop requested' "$F"; then echo "ok   the image saw the stop request:"; else echo "FAIL no 'power: stop requested' on the console: the stop was forced"; fi
grep -a 'power:' "$F" | tail -n 6 || true

t0=$(date +%s)
gcloud compute instances start "$INST" --zone "$ZONE"
IP=$(gcloud compute instances describe "$INST" --zone "$ZONE" \
     --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
put ip "$IP"
URL="http://$IP:$HTTP_PORT"
i=0
until [ "$(curl -s -m 3 "$URL/healthz" || true)" = ok ]; do
	i=$((i + 1))
	[ "$i" -le 100 ] || { echo "FAIL no /healthz 5 minutes after the start (address $IP)"; exit 1; }
	sleep 3
done
echo "ok   start to /healthz: $(( $(date +%s) - t0 )) s (address $IP)"
