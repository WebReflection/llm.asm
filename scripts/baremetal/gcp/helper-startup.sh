#!/bin/bash
# helper-startup.sh -- startup script of an arm64 Debian helper instance.
# @RUN@, @BUCKET@, @PREFIX@, @MODEL_OBJECT@, @PROMPT@, @MAX_TOKENS@ are filled
# in by 2-make-image.sh. The instance's service account needs to read and
# write objects in the bucket.
#
# Builds the image natively, runs the driver tests, records what the Linux
# binary answers with the same model (the expected output of the HTTP test),
# packs the disk image the way Compute Engine imports one, and says so in the
# bucket. It also keeps what this machine (an Arm instance of the same cloud)
# shows of its own hardware: ACPI tables, the gVNIC function, the kernel's
# gve lines.
set -uxo pipefail
GS="gs://@BUCKET@/@PREFIX@/@RUN@"
W=/var/tmp/bm
mkdir -p $W && cd $W
exec > >(tee -a $W/helper.log) 2>&1
(sleep 5400; poweroff) &                        # whatever happens, stop being billed for the CPU

gscp() { gcloud storage cp "$@" || gsutil cp "$@"; }
finish() {      # $1 = status word
	gscp $W/helper.log "$GS/helper.log" || true
	echo "$1" > $W/status
	gscp $W/status "$GS/status" || true
}
[ -f $W/done ] && exit 0                        # a reboot: the work is done
trap 'finish failed' ERR
set -e

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y binutils make mtools dosfstools gdisk tar gzip python3 pciutils ethtool

# this machine: ACPI tables (SPCR: the console; DSDT: where the stop signal
# comes from), the network card as PCI and as Linux drives it
(mkdir -p machine && cd machine
 for t in /sys/firmware/acpi/tables/* /sys/firmware/acpi/tables/dynamic/*; do
	[ -f "$t" ] && cat "$t" > "$(basename "$t").dat"
 done
 dmesg > dmesg-all.txt
 dmesg | grep -i -e acpi -e spcr -e gpio -e pl061 -e pl011 -e ttyS -e ttyAMA -e 'power button' -e gve -e gvnic -e ' its' -e gic > dmesg.txt
 lspci -nn > lspci.txt
 lspci -vvv -nn -xxx -d 1ae0: > lspci-gvnic.txt
 for i in /sys/class/net/*; do
	n=$(basename "$i"); [ "$n" = lo ] && continue
	{ ethtool -i "$n"; ethtool -g "$n"; ethtool -l "$n"; ip -d link show "$n"; } > "ethtool-$n.txt" 2>&1
 done
 cat /proc/interrupts > interrupts.txt
 cat /proc/iomem > iomem.txt
 cat /proc/cmdline > cmdline.txt
 curl -s -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/instance/machine-type' > machine-type.txt
 grep -H . /sys/class/dmi/id/product_name /sys/class/dmi/id/bios_version /sys/class/dmi/id/sys_vendor > dmi.txt
 true) || true
tar -czf machine.tgz machine && gscp machine.tgz "$GS/machine.tgz" || true

gscp "$GS/src.tgz" src.tgz
gscp "$GS/llm.cfg" llm.cfg
gscp "gs://@BUCKET@/@MODEL_OBJECT@" model.asmbin
rm -rf src && mkdir -p src && tar -xzf src.tgz -C src && cd src

make baremetal-a64 inference-a64-fast
make test-ena-a64 test-gvnic-a64 || echo "a driver test failed (continuing; see log)"

# what the same engine answers under Linux, for 5-http-test.sh
build/a64/fast/asm-llm -m ../model.asmbin -p '@PROMPT@' -n @MAX_TOKENS@ > ../expected.txt 2> ../expected.err
gscp ../expected.txt "$GS/expected.txt"
gscp ../expected.err "$GS/expected.err"

make baremetal-image-a64 MODEL=../model.asmbin BM_CFG=../llm.cfg
IMG=build/a64/bm/asmllm-fast/disk.img
ls -l $IMG build/a64/bm/asmllm-fast/BOOTAA64.EFI
sha256sum $IMG build/a64/bm/asmllm-fast/BOOTAA64.EFI
echo image-built > $W/status && gscp $W/status "$GS/status"

# Compute Engine imports a file named disk.raw, a whole number of GiB long,
# in a gzip tar archive of the old GNU format
cd $W
size=$(stat -c %s src/$IMG)
gib=$(( (size + 1073741823) / 1073741824 ))
cp --sparse=always src/$IMG disk.raw
truncate -s ${gib}G disk.raw
sgdisk -e disk.raw                              # backup GPT header to the new end
sgdisk -v disk.raw
sgdisk -p disk.raw
tar --format=oldgnu -Sczf image.tar.gz disk.raw
ls -l disk.raw image.tar.gz
gscp image.tar.gz "$GS/image.tar.gz"
touch $W/done
trap - ERR
finish image-written
