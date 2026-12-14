#!/system/bin/sh
# loopbridge Magisk late_start service script (strictly opt-in).
# Does NOTHING unless `/data/adb/loopbridge/enabled` exists!
MODDIR="${0%/*}"
STATE_DIR="/data/adb/loopbridge"

# Wait for boot completion
while [ "$(getprop sys.boot_completed)" != "1" ]; do
    sleep 2
done

if [ ! -f "${STATE_DIR}/enabled" ]; then
    exit 0
fi

# Optional performance governor hint on big cores when plugged into USB power
if [ -f "${STATE_DIR}/usb_perf_governor" ]; then
    for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        [ -w "$gov" ] && echo performance > "$gov" 2>/dev/null || true
    done
fi

# Start loopbridge TCP worker node on loopback (forwarded cleanly over USB `adb forward tcp:7333 tcp:7333`)
if [ -x "${STATE_DIR}/loopbridge" ] && [ -x "${STATE_DIR}/loopbridge-asm-a64" ]; then
    "${STATE_DIR}/loopbridge" node \
        --bind 127.0.0.1:7333 \
        --id "$(getprop ro.product.device)-arm64" \
        --arch aarch64 \
        --kernel-cmd "${STATE_DIR}/loopbridge-asm-a64" \
        --work-dir "${STATE_DIR}/work" \
        >"${STATE_DIR}/node.log" 2>&1 &
fi
