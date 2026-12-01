#!/bin/bash
# Give charsiu the two things the packaged install does not set up:
#   1. /dev/cpu_dma_latency accessible to the render group, so charsiu can
#      keep the CPUs out of deep idle while the NPU is open;
#   2. the performance CPU governor for stable benchmark numbers.
# Run as root:  sudo ./rock-4d/setup/setup-perf.sh
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }

cat > /usr/lib/udev/rules.d/60-charsiu-cpu-dma-latency.rules <<'EOF'
# charsiu holds /dev/cpu_dma_latency while the NPU is open, to keep the CPUs
# out of deep idle. The node is root-only by default; give it to the group
# that can open the NPU.
KERNEL=="cpu_dma_latency", GROUP="render", MODE="0660"
EOF
udevadm control --reload
udevadm trigger --sysname-match=cpu_dma_latency
chgrp render /dev/cpu_dma_latency
chmod 0660 /dev/cpu_dma_latency

for p in /sys/devices/system/cpu/cpufreq/policy*; do
    echo performance > "$p/scaling_governor"
done

echo "--- state ---"
ls -l /dev/cpu_dma_latency
for p in /sys/devices/system/cpu/cpufreq/policy*; do
    printf '%s: governor=%s cur=%s\n' "$(basename "$p")" \
        "$(cat "$p/scaling_governor")" \
        "$(cat "$p/scaling_cur_freq" 2>/dev/null || echo '?')"
done
echo
echo "DONE."
