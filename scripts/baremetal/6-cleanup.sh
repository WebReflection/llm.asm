#!/bin/sh
# 6-cleanup.sh [--keep-ami] -- terminate the instance (and a leftover helper),
# deregister the AMI, delete its snapshot, a leftover volume and the security
# group. Safe to run twice; reports the instance's running time.
. "$(dirname "$0")/config.sh"
KEEP=${1:-}

for k in instance helper linux-instance linux-bake; do
	ID=$(get "$k")
	[ -n "$ID" ] || continue
	aws ec2 terminate-instances --instance-ids "$ID" >/dev/null 2>&1 || true
	aws ec2 wait instance-terminated --instance-ids "$ID" 2>/dev/null || true
	del "$k"
	echo "terminated $ID"
done
T0=$(get instance-started)
if [ -n "$T0" ]; then
	echo "test instance ran about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes"
	del instance-started
	del ip
fi
VOL=$(get volume)
if [ -n "$VOL" ]; then
	aws ec2 delete-volume --volume-id "$VOL" 2>/dev/null || true
	del volume
	echo "deleted $VOL"
fi
SG=$(get sg)
if [ -n "$SG" ]; then
	# an instance that has only just terminated still holds the group
	i=0
	until aws ec2 delete-security-group --group-id "$SG" 2>/dev/null; do
		aws ec2 describe-security-groups --group-ids "$SG" >/dev/null 2>&1 || break
		i=$((i + 1)); [ "$i" -le 18 ] || break
		sleep 10
	done
	if aws ec2 describe-security-groups --group-ids "$SG" >/dev/null 2>&1; then
		echo "NOT deleted: $SG (still in use; run this script again)" >&2
	else
		del sg
		echo "deleted $SG"
	fi
fi
if [ "$KEEP" = --keep-ami ]; then
	echo "kept AMI $(get ami)"
	exit 0
fi
LAMI=$(get linux-ami)
if [ -n "$LAMI" ]; then
	SNAPS=$(aws ec2 describe-images --image-ids "$LAMI" \
	        --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text 2>/dev/null || true)
	aws ec2 deregister-image --image-id "$LAMI" 2>/dev/null || true
	for s in $SNAPS; do aws ec2 delete-snapshot --snapshot-id "$s" 2>/dev/null || true; done
	del linux-ami
	echo "deregistered $LAMI"
fi
AMI=$(get ami)
if [ -n "$AMI" ]; then
	aws ec2 deregister-image --image-id "$AMI" 2>/dev/null || true
	del ami
	echo "deregistered $AMI"
fi
SNAP=$(get snapshot)
if [ -n "$SNAP" ]; then
	aws ec2 delete-snapshot --snapshot-id "$SNAP" 2>/dev/null || true
	del snapshot
	echo "deleted $SNAP"
fi
echo "left in S3: $S3/$RUN/ (source, log, expected output)"
