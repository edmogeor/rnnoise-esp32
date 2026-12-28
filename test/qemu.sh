#!/bin/sh
# Builds the benchmark and runs it in Espressif's emulator, with and without
# PSRAM. Needs Docker. Timings from the emulator mean nothing.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
image=espressif/idf@sha256:94a9dc3a7828901cd88b9619cb02c00afbde2bdc18fac0d19729de19f9e28fe9 # release-v5.5
exec docker run --rm -i -v "$root:/src:ro" "$image" bash -s <<'IN'
set -e
. "$IDF_PATH/export.sh" >/dev/null 2>&1
cp -r /src /rnnoise-esp32  # the build writes a lock file next to the project
cd /rnnoise-esp32/benchmark
idf.py -B /build -DSDKCONFIG=/build/sdkconfig build >/build.log 2>&1 || { tail -40 /build.log; exit 1; }
! grep -E '(src|main)/.*warning:' /build.log
cd /build
python -m esptool --chip esp32s3 merge_bin --fill-flash-size 4MB -o /psram.bin @flash_args >/dev/null
cp /psram.bin /none.bin
run() {
    name=$1; shift
    timeout 60 qemu-system-xtensa -nographic -machine esp32s3 "$@" \
        -drive "file=/$name.bin,if=mtd,format=raw" -serial "file:/$name.log" >/dev/null 2>&1 &
    pid=$!
    for i in $(seq 55); do
        grep -aqE '^done|FAIL|Guru|abort' "/$name.log" 2>/dev/null && break
        sleep 1
    done
    kill $pid 2>/dev/null || true
    grep -aE '^(SIMD|heap|FAIL|Guru|abort|done)' "/$name.log" | sed "s/^/$name: /"
    grep -aq '^done' "/$name.log" && grep -aqE "$want" "/$name.log"
}
(want='internal, [1-9][0-9]* PSRAM'; run psram -m 8M -global driver=ssi_psram,property=is_octal,value=true) & a=$!
(want='internal, 0 PSRAM'; run none) & b=$!
wait $a; wait $b
IN
