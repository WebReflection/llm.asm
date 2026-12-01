#!/bin/bash
# Install Armbian's edge kernel (rocket NPU driver) and charsiu on ROCK 4D.
# Run as root:  sudo ./rock-4d/setup/setup-kernel-npu.sh
# Then, if SSH runs over the AIC8800 USB Wi-Fi, run setup-wifi-aic8800.sh
# BEFORE rebooting.
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }

MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || true)
case "$MODEL" in
    *"ROCK 4D"*) ;;
    *) echo "this script is for the Radxa ROCK 4D (found: ${MODEL:-unknown})" >&2; exit 1 ;;
esac

echo "board: $MODEL"
echo "current kernel: $(uname -r)"

export DEBIAN_FRONTEND=noninteractive
APT_OPTS=(-y -o DPkg::Lock::Timeout=300 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)

echo "--- installing Armbian edge kernel + DTB ---"
apt-get update
apt-get "${APT_OPTS[@]}" install linux-image-edge-rockchip64 linux-dtb-edge-rockchip64

# The package postinst selects /boot/Image, /boot/dtb and /boot/uInitrd.
# Find the newest edge kernel that is now installed.
KVER=$(ls -1 /boot/vmlinuz-*-edge-rockchip64 2>/dev/null |
       sed 's#.*/vmlinuz-##' | sort -V | tail -1)
if [ -z "$KVER" ]; then
    echo "ERROR: no /boot/vmlinuz-*-edge-rockchip64 after install" >&2
    exit 1
fi
echo "new kernel: $KVER"

ln -sfn "vmlinuz-$KVER" /boot/Image
ln -sfn "dtb-$KVER" /boot/dtb
if [ ! -f "/boot/uInitrd-$KVER" ]; then
    echo "--- generating /boot/uInitrd-$KVER ---"
    update-initramfs -c -k "$KVER"
fi
ln -sfn "uInitrd-$KVER" /boot/uInitrd

test -f "/lib/modules/$KVER/kernel/drivers/accel/rocket/rocket.ko" || {
    echo "ERROR: rocket.ko is missing for $KVER; the edge DTB/driver was not installed" >&2
    exit 1
}
echo "rocket.ko: OK"

echo "--- charsiu (NPU runtime) ---"
apt-get "${APT_OPTS[@]}" install charsiu || \
    echo "WARNING: charsiu was not installed; install it later from the Armbian repo" >&2

echo
echo "--- boot links ---"
ls -l /boot/Image /boot/dtb /boot/uInitrd

echo
if lsusb 2>/dev/null | grep -qi 'AIC 8800'; then
    echo "NOTE: this board has the AIC8800 USB Wi-Fi. If your SSH session runs"
    echo "over it, run  sudo ./rock-4d/setup/setup-wifi-aic8800.sh  now, before"
    echo "rebooting, or the board will come back without network."
    echo
fi
echo "DONE. Reboot into $KVER:"
echo "  sudo reboot"
echo "After reboot verify:"
echo "  uname -r"
echo "  ls -l /dev/accel/accel0"
echo "  lsmod | grep rocket"
