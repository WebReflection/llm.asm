#!/bin/sh
# 4-console.sh [MINUTES] -- poll the serial log of the VM (boot diagnostics)
# and keep the latest copy in out/console-<vm>.txt. Stops when the image says
# it is listening, has fallen back to the console prompt, or has exited. Then
# the screenshot of the VM's display is fetched too (out/screen-<vm>.bmp):
# what the image prints through the firmware before it leaves boot services
# is on the display if it is not in the serial log.
. "$(dirname "$0")/config.sh"
need vm 3-launch.sh
VM=$(get vm)
MIN=${1:-5}
F="$OUT/console-$VM.txt"
i=0
while [ "$i" -lt $((MIN * 4)) ]; do
	az vm boot-diagnostics get-boot-log -g "$RG" -n "$VM" > "$F.new" 2>/dev/null || true
	[ -s "$F.new" ] && mv "$F.new" "$F"
	if [ -f "$F" ] && grep -aqE 'http: listening|serial console|\[exit [0-9]+\]|\*\*\* ' "$F"; then
		break
	fi
	i=$((i + 1))
	sleep 15
done
rm -f "$F.new"
URI=$(az vm get-instance-view -g "$RG" -n "$VM" --query instanceView.bootDiagnostics.consoleScreenshotBlobUri -o tsv 2>/dev/null || true)
if [ -n "$URI" ]; then
	storage_env
	REST=${URI#https://*/}                  # container/blob
	if az storage blob download --container-name "${REST%%/*}" --name "${REST#*/}" \
	      --file "$OUT/screen-$VM.bmp" -o none 2>/dev/null; then
		echo "---- screenshot: $OUT/screen-$VM.bmp"
	fi
fi
echo "---- $F"
if [ -f "$F" ]; then tail -n 80 "$F"; else echo "(no serial output yet)"; fi
