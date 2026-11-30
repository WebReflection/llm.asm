#!/bin/sh
# 4-console.sh [MINUTES] -- poll the serial console output of the instance and
# keep the latest copy in out/console-<id>.txt. Stops when the image says it
# is listening, has fallen back to the console prompt, or has exited.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
ID=$(get instance)
MIN=${1:-10}
F="$OUT/console-$ID.txt"
i=0
while [ "$i" -lt $((MIN * 4)) ]; do
	aws ec2 get-console-output --instance-id "$ID" --latest --output text > "$F.new" 2>/dev/null || true
	[ -s "$F.new" ] && mv "$F.new" "$F"
	if [ -f "$F" ] && grep -aqE 'http: listening|serial console|\[exit [0-9]+\]|\*\*\* ' "$F"; then
		break
	fi
	i=$((i + 1))
	sleep 15
done
echo "---- $F"
if [ -f "$F" ]; then tail -n 80 "$F"; else echo "(no console output yet)"; fi
