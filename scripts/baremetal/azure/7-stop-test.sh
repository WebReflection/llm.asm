#!/bin/sh
# 7-stop-test.sh -- Azure's stop and restart against the running VM, decided
# by what the image itself says: around "az vm stop" and "az vm restart" a
# connection waits on the image's GET /v1/internal/power/event, which the
# image answers when it is asked to stop or restart and with what it will do.
#   an answer     the image saw the request (the Hyper-V shutdown channel works)
#   no answer     the VM went away without the image being told: forced
# Also recorded: seconds until /healthz stops answering, until az returns,
# until /healthz answers again, and the serial log before, during (polled:
# Azure starts the log again at each boot) and after. Results in
# out/stop-test-<vm>.json; exit status 0 only if both requests were seen.
. "$(dirname "$0")/config.sh"
need vm 3-launch.sh
exec python3 "$HERE/stoptest.py" --subscription "$SUBSCRIPTION" --group "$RG" --vm "$(get vm)" \
     --url "http://$(get ip):$HTTP_PORT" --token "$(get token)" --out "$OUT"
