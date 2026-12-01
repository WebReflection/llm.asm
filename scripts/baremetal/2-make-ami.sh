#!/bin/sh
# 2-make-ami.sh -- helper instance builds the image and writes it to an EBS
# volume; then snapshot, register an arm64 UEFI AMI, remove the helper and
# the volume. Run on the workstation after 1-upload-source.sh.
#   HELPER_ID=i-...   use a helper started by hand with out/helper-userdata.sh
. "$(dirname "$0")/config.sh"
need run 1-upload-source.sh

sed -e "s|@RUN@|$RUN|g" -e "s|@BUCKET@|$BUCKET|g" -e "s|@PREFIX@|$PREFIX|g" \
    -e "s|@MODEL_KEY@|$MODEL_KEY|g" -e "s|@PROMPT@|$PROMPT|g" -e "s|@MAX_TOKENS@|$MAX_TOKENS|g" \
    "$HERE/helper-userdata.sh" > "$OUT/helper-userdata.sh"

HELPER=${HELPER_ID:-}
if [ -z "$HELPER" ]; then
	"$LAUNCH" "$HELPER_TYPE" arm64 "$OUT/helper-userdata.sh" | tee "$OUT/helper-launch.txt"
	HELPER=$(grep -o 'i-[0-9a-f]\{8,\}' "$OUT/helper-launch.txt" | head -1)
fi
[ -n "$HELPER" ] || { echo "no helper instance id (set HELPER_ID=)" >&2; exit 1; }
put helper "$HELPER"
aws ec2 wait instance-running --instance-ids "$HELPER"
AZ=$(aws ec2 describe-instances --instance-ids "$HELPER" \
     --query 'Reservations[0].Instances[0].Placement.AvailabilityZone' --output text)

if [ -z "$VOLUME_GIB" ]; then
	VOLUME_GIB=$(( $(aws s3api head-object --bucket "$BUCKET" --key "$MODEL_KEY" --query ContentLength --output text) / 1073741824 + 2 ))
fi
VOL=$(aws ec2 create-volume --availability-zone "$AZ" --size "$VOLUME_GIB" --volume-type gp3 \
      --tag-specifications "ResourceType=volume,Tags=[{Key=Name,Value=llm-asm-baremetal-$RUN}]" \
      --query VolumeId --output text)
put volume "$VOL"
aws ec2 wait volume-available --volume-ids "$VOL"
aws ec2 attach-volume --volume-id "$VOL" --instance-id "$HELPER" --device /dev/sdf >/dev/null

echo "helper $HELPER is building; waiting for $S3/$RUN/status"
i=0
while :; do
	ST=$(aws s3 cp "$S3/$RUN/status" - 2>/dev/null || true)
	case "$ST" in
	image-written) break ;;
	failed) aws s3 cp "$S3/$RUN/helper.log" "$OUT/helper.log" || true
	        echo "helper failed: see $OUT/helper.log" >&2; exit 1 ;;
	esac
	i=$((i + 1))
	[ "$i" -le 120 ] || { echo "helper did not finish in 30 minutes" >&2; exit 1; }
	sleep 15
done
aws s3 cp "$S3/$RUN/helper.log" "$OUT/helper.log"
aws s3 cp "$S3/$RUN/expected.txt" "$OUT/expected.txt"
aws s3 cp "$S3/$RUN/acpi-tables.tgz" "$OUT/acpi-tables.tgz" || true    # the helper's ACPI tables

aws ec2 detach-volume --volume-id "$VOL" >/dev/null
aws ec2 wait volume-available --volume-ids "$VOL"
SNAP=$(aws ec2 create-snapshot --volume-id "$VOL" --description "llm.asm bare metal $RUN" \
       --query SnapshotId --output text)
put snapshot "$SNAP"
aws ec2 wait snapshot-completed --snapshot-ids "$SNAP"
AMI=$(aws ec2 register-image --name "llm-asm-baremetal-$RUN" --architecture arm64 --boot-mode uefi \
      --ena-support --virtualization-type hvm --root-device-name /dev/xvda \
      --block-device-mappings "DeviceName=/dev/xvda,Ebs={SnapshotId=$SNAP,VolumeType=gp3,DeleteOnTermination=true}" \
      --query ImageId --output text)
put ami "$AMI"

aws ec2 terminate-instances --instance-ids "$HELPER" >/dev/null
aws ec2 delete-volume --volume-id "$VOL"
del volume
del helper
echo "AMI $AMI (snapshot $SNAP) from run $RUN"
