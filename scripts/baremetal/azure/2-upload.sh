#!/bin/sh
# 2-upload.sh -- resource group, storage account, and the VHD as a page blob.
# Safe to run again: what exists is kept, the blob is overwritten.
. "$(dirname "$0")/config.sh"
need run 1-make-vhd.sh
[ -f "$OUT/disk.vhd" ] || { echo "no $OUT/disk.vhd: run 1-make-vhd.sh first" >&2; exit 1; }

# Azure makes a resource group NetworkWatcherRG by itself when the first
# virtual network of a region is created. Note whether it is there already,
# so 6-cleanup.sh removes it only if this rig caused it.
if [ -z "$(get netwatcher-before)" ]; then
	put netwatcher-before "$(az group exists --name NetworkWatcherRG)"
fi

case $(rg_ours && echo 0 || echo $?) in
0) ;;
1) az group create --name "$RG" --location "$LOCATION" --tags "$TAG" -o none
   echo "resource group $RG in $LOCATION" ;;
*) echo "resource group $RG exists and is not this rig's: set RG= to another name" >&2; exit 1 ;;
esac

SA=$(get storage)
if [ -z "$SA" ]; then
	SA="llmasm$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 14)"
	put storage "$SA"
fi
if ! az storage account show -g "$RG" -n "$SA" -o none 2>/dev/null; then
	az storage account create -g "$RG" -n "$SA" -l "$LOCATION" --sku Standard_LRS --kind StorageV2 \
	   --min-tls-version TLS1_2 --allow-blob-public-access false -o none
	echo "storage account $SA"
fi
storage_env
az storage container create --name vhds -o none
BLOB="llm-asm-$RUN.vhd"
az storage blob upload --container-name vhds --name "$BLOB" --file "$OUT/disk.vhd" --type page --overwrite -o none
put blob "https://$SA.blob.core.windows.net/vhds/$BLOB"
echo "uploaded $(get blob) ($(wc -c < "$OUT/disk.vhd" | tr -d ' ') bytes)"
