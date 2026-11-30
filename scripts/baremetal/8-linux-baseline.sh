#!/bin/sh
# 8-linux-baseline.sh TYPE [N] -- the same measurements as 7-coldstart.sh for
# the same engine and model under Linux: Amazon Linux 2023 arm64, the repo's
# Go server and asm-llm as a systemd service enabled at boot.
#
#   1. bake: a helper instance ($HELPER_TYPE) installs everything from user data
#      (linux-userdata.sh), then an AMI is made from it, so that the measured
#      boots install nothing
#   2. launch / restart / bench with coldstart.py, as for the bare-metal AMI
#   3. memory: MemTotal - MemAvailable of the whole system and the resident
#      size of the two processes, read from port 8081 of a running instance
#   4. clean up: instances, the baked AMI and its snapshots
# Needs 1-upload-source.sh (source in S3) and, for the bench comparison,
# 7-coldstart.sh on the same TYPE (out/coldstart.csv holds both).
. "$(dirname "$0")/config.sh"
need run 1-upload-source.sh
TYPE=${1:?usage: 8-linux-baseline.sh INSTANCE_TYPE [N]}
N=${2:-3}
CSV="$OUT/coldstart.csv"
SG=$(ensure_sg)
MYIP=${MYIP:-$(curl -fsS https://checkip.amazonaws.com)}
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8081 \
    --cidr "$MYIP/32" >/dev/null 2>&1 || true

# ---- 1. bake ----
sed -e "s|@RUN@|$RUN|g" -e "s|@BUCKET@|$BUCKET|g" -e "s|@PREFIX@|$PREFIX|g" -e "s|@MODEL_KEY@|$MODEL_KEY|g" \
    -e "s|@MODEL_NAME@|$MODEL_NAME|g" "$HERE/linux-userdata.sh" > "$OUT/linux-userdata.sh"
BAKE=${BAKE_ID:-}
if [ -z "$BAKE" ]; then
	"$LAUNCH" "$HELPER_TYPE" arm64 "$OUT/linux-userdata.sh" | tee "$OUT/linux-launch.txt"
	BAKE=$(grep -o 'i-[0-9a-f]\{8,\}' "$OUT/linux-launch.txt" | head -1)
fi
[ -n "$BAKE" ] || { echo "no instance id (set BAKE_ID=)" >&2; exit 1; }
put linux-bake "$BAKE"
i=0
while :; do
	ST=$(aws s3 cp "$S3/$RUN/linux-status" - 2>/dev/null || true)
	[ "$ST" = linux-ready ] && break
	[ "$ST" = failed ] && { aws s3 cp "$S3/$RUN/linux.log" "$OUT/linux.log" || true; echo "bake failed: $OUT/linux.log" >&2; exit 1; }
	i=$((i + 1)); [ "$i" -le 120 ] || { echo "bake did not finish in 30 minutes" >&2; exit 1; }
	sleep 15
done
LAMI=$(aws ec2 create-image --instance-id "$BAKE" --name "llm-asm-linux-baseline-$RUN-$TYPE" \
       --query ImageId --output text)
put linux-ami "$LAMI"
aws ec2 wait image-available --image-ids "$LAMI"
aws ec2 terminate-instances --instance-ids "$BAKE" >/dev/null
del linux-bake

# ---- 2. the same timings (no token: the Go server has none) ----
python3 "$HERE/coldstart.py" launch --label linux --type "$TYPE" --ami "$LAMI" --sg "$SG" --port 8080 \
    --prompt "$PROMPT" --tokens "$MAX_TOKENS" -n "$N" --csv "$CSV" --token "" --tag "llm-asm-linux-$RUN"
python3 "$HERE/coldstart.py" restart --label linux --type "$TYPE" --ami "$LAMI" --sg "$SG" --port 8080 \
    --prompt "$PROMPT" --tokens "$MAX_TOKENS" -n "$N" --csv "$CSV" --token "" --tag "llm-asm-linux-$RUN"

# ---- 3. throughput and memory on one more instance ----
ID=$(aws ec2 run-instances --image-id "$LAMI" --instance-type "$TYPE" --security-group-ids "$SG" \
     --associate-public-ip-address \
     --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=llm-asm-linux-$RUN}]" \
     --query 'Instances[0].InstanceId' --output text)
put linux-instance "$ID"
aws ec2 wait instance-running --instance-ids "$ID"
IP=$(aws ec2 describe-instances --instance-ids "$ID" \
     --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
URL="http://$IP:8080"
python3 "$HERE/coldstart.py" url --label linux --type "$TYPE" --url "$URL" --csv "$OUT/coldstart-warmup.csv" \
    --prompt "$PROMPT" --tokens 8 --token ""
T=$(curl -fsS -m 5 "http://$IP:8081/threads" || echo "?")
python3 "$HERE/coldstart.py" bench --label linux --type "$TYPE" --url "$URL" --prompt "$PROMPT" \
    --tokens 256 -n "$N" --csv "$CSV" --token "" --threads "$T"
sleep 6
curl -fsS -m 5 "http://$IP:8081/meminfo" > "$OUT/linux-meminfo-$TYPE.txt" || true
aws ec2 terminate-instances --instance-ids "$ID" >/dev/null
del linux-instance

# ---- 4. the baked AMI and its snapshots ----
SNAPS=$(aws ec2 describe-images --image-ids "$LAMI" \
        --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text)
aws ec2 deregister-image --image-id "$LAMI"
for s in $SNAPS; do aws ec2 delete-snapshot --snapshot-id "$s" || true; done
del linux-ami

python3 "$HERE/summary.py" "$CSV"
python3 "$HERE/memory.py" "$OUT/linux-meminfo-$TYPE.txt" "$OUT/boot-$TYPE.json" || true
