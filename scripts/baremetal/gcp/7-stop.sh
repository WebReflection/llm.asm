#!/bin/sh
# 7-stop.sh -- the stop request: stop the instance, time it, start it again
# and time the way back to /healthz. Compute Engine sends the guest an ACPI
# soft-off signal and forces the stop when the guest has not powered off
# after its shutdown period.
# The record of what the image saw is its own answer: a connection waits on
# GET /v1/internal/power/event, which the image answers when a request
# arrives and before it powers off (out/stop-event.json). The console's
# "power:" lines are the second source. Works with an external address
# (EXTERNAL_IP=1 at 3-launch.sh) and through an IAP tunnel; through the
# tunnel the start time includes the seconds IAP needs to see the instance.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
INST=$(get instance)
AUTH="Authorization: Bearer $(get token)"
F="$OUT/stop-console-$INST.txt"
EV="$OUT/stop-event.json"
rm -f "$EV"

WAITER=""
if tunnel_open; then
	echo "source: $(curl -s -m 10 -H "$AUTH" "$URL/v1/internal/power" || echo '(no answer)')"
	curl -s -m 600 -H "$AUTH" -o "$EV" "$URL/v1/internal/power/event" &
	WAITER=$!
	sleep 1
else
	echo "the image cannot be asked (no connection): the console is the only record"
fi

t0=$(date +%s)
gcloud compute instances stop "$INST" --zone "$ZONE"
t1=$(date +%s)
if [ -n "$WAITER" ]; then
	( sleep 5; kill "$WAITER" 2>/dev/null ) &
	wait "$WAITER" 2>/dev/null || true
fi
tunnel_close
gcloud compute instances get-serial-port-output "$INST" --zone "$ZONE" --port 1 > "$F" 2>/dev/null || true
echo "stop took $((t1 - t0)) s (status $(gcloud compute instances describe "$INST" --zone "$ZONE" --format='value(status)'))"
fail=0
if [ -s "$EV" ] && grep -q '"request"' "$EV"; then
	echo "ok   the image answered the stop request: $(cat "$EV")"
elif grep -aq 'power:.*requested' "$F"; then
	echo "ok   the console shows the stop request (no answer on /v1/internal/power/event)"
else
	echo "FAIL the image reported no stop request, on the event connection or on the console: the stop was forced, or ended before the image saw it"
	fail=1
fi
grep -a 'power:' "$F" | tail -n 6 || true

t0=$(date +%s)
gcloud compute instances start "$INST" --zone "$ZONE"
IP=$(gcloud compute instances describe "$INST" --zone "$ZONE" \
     --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
put ip "$IP"
i=0
ok=0
if tunnel_open; then
	while [ "$i" -lt 60 ]; do
		if [ "$(curl -s -m 3 "$URL/healthz" || true)" = ok ]; then ok=1; break; fi
		i=$((i + 1))
		sleep 2
	done
fi
tunnel_close
if [ "$ok" = 1 ]; then
	echo "ok   start to /healthz: $(( $(date +%s) - t0 )) s${IP:+ (direct)}"
else
	echo "FAIL no /healthz after the start; the console says:"
	"$HERE/4-console.sh" 1 | grep -aE 'gvnic:|net:|dhcp:|http:|serial console' | tail -n 20
	fail=1
fi
exit $fail
