#!/bin/sh
# 0-check.sh -- read-only: who is signed in, whether the subscription can be
# used, whether the VM sizes are offered to it in $LOCATION, and the vCPU
# quota. Creates nothing.
. "$(dirname "$0")/config.sh"

echo "---- account ($AZURE_CONFIG_DIR)"
az account show --query '{subscription:name, id:id, state:state, user:user.name}' -o table
echo "---- ARM64 D-series sizes in $LOCATION (a Restrictions entry means: not available to this subscription)"
az vm list-skus -l "$LOCATION" --resource-type virtualMachines --size Standard_D2p --all \
   --query "[].{size:name, restrictions:join(',', restrictions[].reasonCode)}" -o table
echo "---- vCPU usage in $LOCATION"
az vm list-usage -l "$LOCATION" \
   --query "[?contains(name.value, 'cores') || contains(name.value, 'pls') || contains(name.value, 'DPS') || contains(name.value, 'Dps')].{name:name.localizedValue, used:currentValue, limit:limit}" -o table
case $(rg_ours && echo 0 || echo $?) in
0) echo "---- resource group $RG exists (this rig's):"; az resource list -g "$RG" --query '[].{name:name, type:type}' -o table ;;
1) echo "---- resource group $RG does not exist yet" ;;
*) echo "---- resource group $RG exists and is NOT this rig's: set RG= to another name" ;;
esac
