#!/bin/sh
# 7-stop.sh -- the stop request: stop the instance, time it, keep what the
# console said, start it again and wait for /healthz (through an IAP tunnel
# when the instance has no external address). Compute Engine sends the guest
# an ACPI soft-off signal and forces the stop when the guest has not powered
# off after its shutdown period. Shows whether the image saw the signal
# ("power: stop requested" on the console) and how long each took.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
INST=$(get instance)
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
i=0
while :; do
	if tunnel_open && [ "$(curl -s -m 3 "$URL/healthz" || true)" = ok ]; then break; fi
	i=$((i + 1))
	if [ "$i" -gt 40 ]; then
		tunnel_close
		echo "FAIL no /healthz after the start; the console says:"
		"$HERE/4-console.sh" 1 | grep -aE 'gvnic:|net:|dhcp:|http:|serial console' | tail -n 20
		exit 1
	fi
	sleep 3
done 2>/dev/null
tunnel_close
echo "ok   start to /healthz: $(( $(date +%s) - t0 )) s"
