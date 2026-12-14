#!/usr/bin/env bash
# Universal Rooted Android ARM64 (`aarch64`) Deploy & Benchmark Script for loopbridge.
# Works with any rooted arm64-v8a Android / LineageOS device over USB-C ADB.
#
# Non-destructive: installs ONLY under `/data/local/tmp/loopbridge/` — never flashes partitions!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
A64_BIN="${REPO_ROOT}/asm/loopbridge-asm-a64"
REMOTE_DIR="/data/local/tmp/loopbridge"
PORT="${LOOPBRIDGE_PHONE_PORT:-7333}"

if ! command -v adb >/dev/null 2>&1; then
    echo "error: \`adb\` not found (install android-tools)." >&2
    exit 1
fi

if [[ ! -x "$A64_BIN" ]]; then
    echo "[1/4] Cross-assembling 4.7 KB zero-libc AArch64 NEON kernel..."
    make -C "${REPO_ROOT}/asm" aarch64
fi

echo "[2/4] Probing connected Android device via adb..."
adb wait-for-device
DEVICE_MODEL="$(adb shell getprop ro.product.model | tr -d '\r')"
DEVICE_CODENAME="$(adb shell getprop ro.product.device | tr -d '\r')"
DEVICE_ABI="$(adb shell getprop ro.product.cpu.abi | tr -d '\r')"
MEM_TOTAL_KB="$(adb shell awk '/MemTotal/ {print $2}' /proc/meminfo | tr -d '\r')"
MEM_AVAIL_KB="$(adb shell awk '/MemAvailable/ {print $2}' /proc/meminfo | tr -d '\r')"
echo "  Device: ${DEVICE_MODEL} (codename=${DEVICE_CODENAME}, abi=${DEVICE_ABI})"
echo "  Memory: $((MEM_AVAIL_KB / 1024)) MiB available / $((MEM_TOTAL_KB / 1024)) MiB total"

if [[ "$DEVICE_ABI" != "arm64-v8a" ]]; then
    echo "error: expected arm64-v8a device, got '${DEVICE_ABI}'" >&2
    exit 1
fi

echo "[3/4] Generating synthetic OPTLOOP1 test model & pushing 4.7 KB zero-libc binary..."
TMP_MODEL="$(mktemp -t loopbridge-a64-bench.XXXXXX.optloop)"
trap 'rm -f "$TMP_MODEL"' EXIT
python3 - "$TMP_MODEL" "${REPO_ROOT}/asm" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
import verify_parity
verify_parity.build_synthetic_model(sys.argv[1], dim=256, n_in=2, n_loop=4, n_out=2, mhc=1)
PY

adb shell "mkdir -p '${REMOTE_DIR}'"
adb push "$A64_BIN" "${REMOTE_DIR}/loopbridge-asm-a64" >/dev/null
adb push "$TMP_MODEL" "${REMOTE_DIR}/bench.optloop" >/dev/null
adb shell "chmod 755 '${REMOTE_DIR}/loopbridge-asm-a64'"

echo "[4/4] Running live on-silicon benchmark on ${DEVICE_CODENAME} (dim=256, 2+4xK+2, 2-stream mHC)..."
for k in 1 2 4; do
    echo -n "  [K=${k}] "
    adb shell "'${REMOTE_DIR}/loopbridge-asm-a64' '${REMOTE_DIR}/bench.optloop' ${k}"
done

echo ""
echo "Success! To forward a TCP pipeline worker port over USB-C (<1 ms RTT):"
echo "  adb forward tcp:${PORT} tcp:${PORT}"
echo "  # Then pair with your PC: loopbridge cluster plan --include-edge-arm64"
