#!/bin/sh
# 2-make-image.sh -- a helper instance builds the disk image and leaves it in
# the bucket as image.tar.gz; an arm64 UEFI image with the gVNIC feature is
# made from that; the helper is deleted. Run on the workstation after
# 1-upload-source.sh. Each step is skipped if its result exists.
. "$(dirname "$0")/config.sh"
need run 1-upload-source.sh
need model-object 1-upload-source.sh
HELPER="$NAME-helper"

status() { gcloud storage cat "$GS/status" 2>/dev/null || true; }

if exists image "$NAME"; then
	put image "$NAME"
	echo "image $NAME exists"
else
	if [ "$(status)" != image-written ]; then
		if ! exists instance "$HELPER"; then
			sed -e "s|@RUN@|$RUN|g" -e "s|@BUCKET@|$BUCKET|g" -e "s|@PREFIX@|$PREFIX|g" \
			    -e "s|@MODEL_OBJECT@|$(get model-object)|g" -e "s|@PROMPT@|$PROMPT|g" \
			    -e "s|@MAX_TOKENS@|$MAX_TOKENS|g" "$HERE/helper-startup.sh" > "$OUT/helper-startup.sh"
			# the helper runs as the project's default Compute Engine service
			# account; that account may read and write this bucket
			NUM=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
			gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
				--member "serviceAccount:$NUM-compute@developer.gserviceaccount.com" \
				--role roles/storage.objectAdmin >/dev/null
			put helper "$HELPER"
			# shellcheck disable=SC2046
			gcloud compute instances create "$HELPER" --zone "$ZONE" --machine-type "$HELPER_TYPE" \
				--image-family "$HELPER_IMAGE_FAMILY" --image-project "$HELPER_IMAGE_PROJECT" \
				--boot-disk-size 20GB --boot-disk-type "$(disk_type "$HELPER_TYPE")" \
				--network-interface "network=$NETWORK,nic-type=GVNIC" --scopes storage-rw \
				--metadata-from-file "startup-script=$OUT/helper-startup.sh" \
				--labels "$LABELS" $(limit_flags)
		fi
		put helper "$HELPER"
		echo "helper $HELPER is building; waiting for $GS/status"
		i=0
		while :; do
			ST=$(status)
			case "$ST" in
			image-written) break ;;
			failed) gcloud storage cp "$GS/helper.log" "$OUT/helper.log" || true
			        echo "helper failed: see $OUT/helper.log (the helper is kept; 6-cleanup.sh deletes it)" >&2; exit 1 ;;
			esac
			i=$((i + 1))
			if [ "$i" -gt 160 ]; then
				gcloud compute instances get-serial-port-output "$HELPER" --zone "$ZONE" > "$OUT/helper-console.txt" 2>/dev/null || true
				echo "helper did not finish in 40 minutes: see $OUT/helper-console.txt" >&2; exit 1
			fi
			sleep 15
		done
	fi
	gcloud storage cp "$GS/helper.log" "$OUT/helper.log" || true
	gcloud storage cp "$GS/expected.txt" "$OUT/expected.txt"
	gcloud storage cp "$GS/machine.tgz" "$OUT/machine.tgz" || true    # the helper's ACPI tables, PCI and gve details
	put image "$NAME"
	gcloud compute images create "$NAME" --source-uri "$GS/image.tar.gz" --architecture ARM64 \
		--guest-os-features UEFI_COMPATIBLE,GVNIC --storage-location "$REGION" --labels "$LABELS"
fi
[ -f "$OUT/expected.txt" ] || gcloud storage cp "$GS/expected.txt" "$OUT/expected.txt"

if exists instance "$HELPER"; then
	gcloud compute instances delete "$HELPER" --zone "$ZONE"
fi
del helper
echo "image $NAME from run $RUN"
