#!/bin/sh
# 6-cleanup.sh [--keep-image] [--keep-bucket] -- delete what the rig made:
# the test instance, a leftover helper or facts instance (and any other
# instance carrying the rig's label), an open IAP tunnel, the firewall rule,
# the image, the run's objects, and the bucket if the rig created it. Safe
# to run twice.
#   --keep-image    keep image, bucket and run id for another 3-launch.sh
#   --keep-bucket   keep the bucket (with the model in it) for the next run
. "$(dirname "$0")/config.sh"
KEEP_IMAGE=0
KEEP_BUCKET=0
for a in "$@"; do
	case "$a" in
	--keep-image) KEEP_IMAGE=1; KEEP_BUCKET=1 ;;
	--keep-bucket) KEEP_BUCKET=1 ;;
	*) echo "usage: 6-cleanup.sh [--keep-image] [--keep-bucket]" >&2; exit 2 ;;
	esac
done

tunnel_close

# instances: the ones this run recorded, then anything else with the label
LIST=$(gcloud compute instances list --filter='labels.rig=llm-asm-baremetal' --format='value(name,zone.basename())' 2>/dev/null || true)
for k in instance helper facts; do
	N=$(get "$k")
	[ -n "$N" ] && LIST="$LIST
$N	$ZONE"
done
printf '%s\n' "$LIST" | sort -u | while read -r N Z; do
	[ -n "$N" ] || continue
	if gcloud compute instances delete "$N" --zone "${Z:-$ZONE}" >/dev/null 2>&1; then echo "deleted instance $N"; fi
done
del instance
del helper
del facts
T0=$(get instance-started)
if [ -n "$T0" ]; then
	echo "test instance existed about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes"
	del instance-started
	del ip
fi

FW=$(get firewall)
if [ -n "$FW" ]; then
	gcloud compute firewall-rules delete "$FW" >/dev/null 2>&1 && echo "deleted firewall rule $FW"
	if exists firewall "$FW"; then echo "NOT deleted: firewall rule $FW (run this script again)" >&2; else del firewall; fi
fi
for FW in $(gcloud compute firewall-rules list --filter='name~^llm-asm-bm-' --format='value(name)' 2>/dev/null || true); do
	gcloud compute firewall-rules delete "$FW" >/dev/null 2>&1 && echo "deleted firewall rule $FW"
done

if [ "$KEEP_IMAGE" = 1 ]; then
	echo "kept image $(get image), gs://$BUCKET and run $RUN"
	exit 0
fi
for IMG in $(get image) $(gcloud compute images list --no-standard-images --filter='labels.rig=llm-asm-baremetal' --format='value(name)' 2>/dev/null || true); do
	gcloud compute images delete "$IMG" >/dev/null 2>&1 && echo "deleted image $IMG"
done
IMG=$(get image)
if [ -n "$IMG" ] && exists image "$IMG"; then echo "NOT deleted: image $IMG (run this script again)" >&2; else del image; fi

if [ -n "$RUN" ] && exists bucket "$BUCKET"; then
	gcloud storage rm -r "$GS/" >/dev/null 2>&1 && echo "deleted $GS/"
fi
if [ "$KEEP_BUCKET" = 1 ]; then
	exists bucket "$BUCKET" && echo "kept gs://$BUCKET (the model and the helper's service account binding stay)"
elif [ "$(get bucket-created)" = "$BUCKET" ]; then
	gcloud storage rm -r "gs://$BUCKET" >/dev/null 2>&1 && echo "deleted bucket gs://$BUCKET"
	if exists bucket "$BUCKET"; then echo "NOT deleted: gs://$BUCKET (run this script again)" >&2; else del bucket-created; del model-object; fi
elif exists bucket "$BUCKET"; then
	echo "left alone: gs://$BUCKET was not created by this rig (model under in/)"
fi
del run
del token
del model-name
echo "local results stay in $OUT/"
