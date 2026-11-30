#!/bin/sh
# 7-stop-test.sh -- the stop and restart requests of Azure against the running
# VM: "az vm stop" (Azure asks the guest to shut down over the Hyper-V
# shutdown channel and waits for it), start again, "az vm restart". Times
# each and shows the image's power: lines from the serial log.
. "$(dirname "$0")/config.sh"
need vm 3-launch.sh
VM=$(get vm)
URL="http://$(get ip):$HTTP_PORT"
F="$OUT/stop-console-$VM.txt"

up() {  # wait until /healthz answers; print the seconds it took
	_t=$(date +%s); _i=0
	until curl -fsS -m 3 -o /dev/null "$URL/healthz" 2>/dev/null; do
		_i=$((_i + 1)); [ "$_i" -le 100 ] || { echo "no answer from $URL/healthz" >&2; return 1; }
		sleep 2
	done
	echo "$(( $(date +%s) - _t ))"
}
log() { az vm boot-diagnostics get-boot-log -g "$RG" -n "$VM" > "$F" 2>/dev/null || true; grep -a 'power:' "$F" | tail -n 4 || true; }
state() { az vm get-instance-view -g "$RG" -n "$VM" --query "instanceView.statuses[?starts_with(code, 'PowerState')].code | [0]" -o tsv; }

up >/dev/null
t=$(date +%s); az vm stop -g "$RG" -n "$VM" -o none
echo "az vm stop returned after $(( $(date +%s) - t )) s; $(state)"
log
t=$(date +%s); az vm start -g "$RG" -n "$VM" -o none
echo "az vm start returned after $(( $(date +%s) - t )) s; /healthz after $(up) s more"
t=$(date +%s); az vm restart -g "$RG" -n "$VM" -o none
echo "az vm restart returned after $(( $(date +%s) - t )) s; /healthz after $(up) s more"
log
echo "serial log: $F"
