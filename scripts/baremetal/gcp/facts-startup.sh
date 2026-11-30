#!/bin/bash
# facts-startup.sh -- startup script of the instance of 8-facts.sh: print what
# this machine shows of its hardware on the serial console, between two
# marker lines, then power off. Uses only what a stock image has (no network
# is needed). Binary tables go out as gzip + base64 between "==== begin NAME"
# and "==== end NAME".
exec > /dev/console 2>&1
blob() {        # $1 = name, $2 = file
	echo "==== begin $1"
	gzip -c "$2" | base64 -w 76
	echo "==== end $1"
}
echo "==== llm-asm facts start"
echo "== machine"
curl -s -m 5 -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/instance/machine-type'; echo
grep -H . /sys/class/dmi/id/product_name /sys/class/dmi/id/bios_version /sys/class/dmi/id/sys_vendor
uname -r
cat /proc/cmdline
echo "== dmesg: console, ACPI, interrupt controller, power button, gve"
dmesg | grep -i -e spcr -e 'console' -e ttyS -e ttyAMA -e pl011 -e 'acpi:' -e gpio -e pl061 -e 'power button' -e gve -e gvnic -e ' its' -e gic
echo "== PCI functions: address vendor device class revision"
for d in /sys/bus/pci/devices/*; do
	echo "$(basename "$d") $(cat "$d/vendor") $(cat "$d/device") $(cat "$d/class") $(cat "$d/revision")"
done
for d in /sys/bus/pci/devices/*; do
	[ "$(cat "$d/vendor")" = 0x1ae0 ] || continue
	echo "== gVNIC $(basename "$d"): BARs (start end flags), driver, configuration space"
	cat "$d/resource" | head -6
	basename "$(readlink "$d/driver")"
	od -An -tx1 -v "$d/config"
done
echo "== network interfaces"
for i in /sys/class/net/*; do
	n=$(basename "$i"); [ "$n" = lo ] && continue
	echo "$n mtu $(cat "$i/mtu") address $(cat "$i/address") queues $(ls "$i/queues" | tr '\n' ' ')"
	command -v ethtool >/dev/null && { ethtool -i "$n"; ethtool -g "$n"; }
done
ip -4 addr; ip route
grep -i -e gve -e ITS /proc/interrupts | head -8
echo "== ACPI tables"
ls -l /sys/firmware/acpi/tables/
for t in SPCR DSDT APIC IORT MCFG FACP; do
	[ -f /sys/firmware/acpi/tables/$t ] && blob $t /sys/firmware/acpi/tables/$t
done
for t in /sys/firmware/acpi/tables/SSDT*; do
	[ -f "$t" ] && blob "$(basename "$t")" "$t"
done
echo "==== llm-asm facts end"
sleep 5
poweroff
