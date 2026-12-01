#!/bin/bash
# Rebuild the AIC8800 USB Wi-Fi DKMS module for the edge kernel.
# Run BEFORE rebooting into the edge kernel if SSH runs over that Wi-Fi:
#   sudo ./rock-4d/setup/setup-wifi-aic8800.sh
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }

if ! lsusb 2>/dev/null | grep -qi 'AIC 8800'; then
    echo "no AIC8800 USB Wi-Fi found; nothing to do"
    exit 0
fi

KVER=$(readlink -f /boot/Image 2>/dev/null | sed 's#.*/vmlinuz-##')
case "$KVER" in
    *-edge-rockchip64) ;;
    *) echo "ERROR: /boot/Image is not an edge kernel ($KVER)" >&2; exit 1 ;;
esac
echo "edge kernel: $KVER"

export DEBIAN_FRONTEND=noninteractive
APT_OPTS=(-y -o DPkg::Lock::Timeout=300 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)

# The edge headers package's postinst builds the kbuild host tools and runs
# /etc/kernel/header_postinst.d (DKMS) for the installed module.
echo "--- installing linux-headers-$KVER ---"
apt-get "${APT_OPTS[@]}" install linux-headers-edge-rockchip64

echo "--- building the aic8800 DKMS module for $KVER ---"
dkms autoinstall -k "$KVER" || true

MOD1="/lib/modules/$KVER/updates/dkms/aic8800_fdrv_usb.ko"
MOD2="/lib/modules/$KVER/updates/dkms/aic8800_fdrv.ko"
if [ -f "$MOD1" ] || [ -f "$MOD1.xz" ] || [ -f "$MOD1.zst" ] || \
   [ -f "$MOD2" ] || [ -f "$MOD2.xz" ] || [ -f "$MOD2.zst" ]; then
    echo "Wi-Fi module for $KVER: OK"
    depmod -a "$KVER"
else
    echo "ERROR: the aic8800 module was not built for $KVER." >&2
    echo "Do not reboot over Wi-Fi: use Ethernet or a local console." >&2
    exit 2
fi
echo "DONE."
