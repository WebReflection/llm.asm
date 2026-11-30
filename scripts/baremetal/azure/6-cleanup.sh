#!/bin/sh
# 6-cleanup.sh [--keep-image] -- delete the resource group and with it
# everything the scripts created (VM, disk, network interface, public address,
# virtual network, security group, storage account with the VHD and the boot
# diagnostics). Waits until Azure reports the group gone. Safe to run twice.
# The NetworkWatcherRG group Azure creates by itself with the first virtual
# network of a region goes too, if 2-upload.sh found it absent.
#
# --keep-image deletes only what a launch creates (VM, its disk, network
# interface and public address) and keeps the uploaded VHD for another
# 3-launch.sh. The storage account then keeps costing a little.
. "$(dirname "$0")/config.sh"
KEEP=${1:-}

T0=$(get vm-started)
case $(rg_ours && echo 0 || echo $?) in
1) echo "resource group $RG does not exist: nothing to delete" ;;
2) echo "resource group $RG is not this rig's: nothing deleted" >&2; exit 1 ;;
0)
	if [ "$KEEP" = --keep-image ]; then
		VM=$(get vm)
		if [ -n "$VM" ]; then
			az vm delete -g "$RG" -n "$VM" --yes -o none 2>/dev/null || true
			echo "deleted VM $VM"
		fi
		for n in $(az network nic list -g "$RG" --query '[].name' -o tsv); do
			az network nic delete -g "$RG" -n "$n" -o none && echo "deleted network interface $n"
		done
		for n in $(az network public-ip list -g "$RG" --query '[].name' -o tsv); do
			az network public-ip delete -g "$RG" -n "$n" -o none && echo "deleted public address $n"
		done
		for n in $(az disk list -g "$RG" --query '[].name' -o tsv); do
			az disk delete -g "$RG" -n "$n" --yes -o none && echo "deleted disk $n"
		done
		echo "kept in $RG:"
		az resource list -g "$RG" --query '[].{name:name, type:type}' -o table
	else
		az group delete --name "$RG" --yes -o none
		if [ "$(az group exists --name "$RG")" = true ]; then
			echo "NOT deleted: resource group $RG (run this script again)" >&2
			exit 1
		fi
		echo "deleted resource group $RG and everything in it"
		# the NetworkWatcherRG Azure made for the rig's virtual network, if it
		# was not there before and holds nothing but that region's watcher
		if [ "$(get netwatcher-before)" = false ] && [ "$(az group exists --name NetworkWatcherRG)" = true ]; then
			others=$(az resource list -g NetworkWatcherRG --query "[?name!='NetworkWatcher_$LOCATION'].name" -o tsv)
			if [ -z "$others" ]; then
				az group delete --name NetworkWatcherRG --yes -o none
				echo "deleted resource group NetworkWatcherRG (Azure made it for the rig's virtual network)"
			else
				echo "kept NetworkWatcherRG: it holds more than NetworkWatcher_$LOCATION" >&2
			fi
		fi
		del netwatcher-before
		del storage
		del blob
	fi ;;
esac
if [ -n "$T0" ]; then
	echo "the VM existed for about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes"
fi
for k in vm vm-started ip disk; do del "$k"; done
