#!/bin/sh
# 3-launch.sh TYPE -- start one instance of TYPE (e.g. c4a-standard-4,
# n4a-standard-4, t2a-standard-4) from the image, with a firewall rule that
# opens the HTTP port to this machine's public address only. No SSH key, no
# service account: the image has neither SSH nor a use for credentials.
# Secure Boot stays off (the image is not signed).
. "$(dirname "$0")/config.sh"
need image 2-make-image.sh
TYPE=${1:?usage: 3-launch.sh MACHINE_TYPE}
INST="$NAME-$TYPE"

OLD=$(get instance)
if [ -n "$OLD" ] && [ "$OLD" != "$INST" ]; then
	echo "instance $OLD of this run still exists: ./6-cleanup.sh --keep-image first" >&2; exit 1
fi
if ! exists firewall "$NAME"; then
	IP=${MYIP:-$(curl -fsS https://checkip.amazonaws.com)}
	put firewall "$NAME"
	gcloud compute firewall-rules create "$NAME" --network "$NETWORK" --direction INGRESS \
		--allow "tcp:$HTTP_PORT" --source-ranges "$IP/32" --target-tags "$NAME" \
		--description "llm.asm bare-metal test: HTTP from one address"
fi
put firewall "$NAME"
if ! exists instance "$INST"; then
	put instance "$INST"
	put instance-started "$(date -u +%s)"
	# shellcheck disable=SC2046
	gcloud compute instances create "$INST" --zone "$ZONE" --machine-type "$TYPE" --image "$(get image)" \
		--boot-disk-size 10GB --boot-disk-type "$(disk_type "$TYPE")" \
		--network-interface "network=$NETWORK,nic-type=GVNIC" --tags "$NAME" \
		--no-service-account --no-scopes --no-shielded-secure-boot \
		--labels "$LABELS" $(limit_flags)
fi
put instance "$INST"
IP=$(gcloud compute instances describe "$INST" --zone "$ZONE" \
     --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
put ip "$IP"
echo "instance $INST at ${IP:-(no external address)}; HTTP port $HTTP_PORT open to this address only"
