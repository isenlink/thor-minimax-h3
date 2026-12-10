#!/usr/bin/env bash
set -euo pipefail

# Reserve 51.0 GiB (26112 x 2 MiB HugePages) for Automotive Thor-U GPU VRAM pool
# Leaves ~4.0 GiB physical Host RAM (plus optional swap) for OS & Video VAE decode.
TARGET_PAGES="${1:-26112}"
HUGE_NODE="/sys/devices/system/node/node0/hugepages/hugepages-2048kB/nr_hugepages"

if [[ ! -w "${HUGE_NODE}" ]]; then
  echo "ERROR: ${HUGE_NODE} not writable. Run as root on Automotive Thor-U." >&2
  exit 1
fi

sync
echo 3 > /proc/sys/vm/drop_caches
echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
echo "${TARGET_PAGES}" > "${HUGE_NODE}"

echo "=== HugePages & Memory Status ==="
grep -E "^(MemTotal|MemAvailable|SwapTotal|SwapFree|HugePages_Total|HugePages_Free)" /proc/meminfo
