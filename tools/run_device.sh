#!/usr/bin/env bash
# Pushes the test binaries to a HarmonyOS device/emulator over hdc, probes for OpenCL and runs
# the comparison. The log is saved to build/run-<target>-<arch>.log.
#
#   tools/run_device.sh <hdc-target> <x86_64|aarch64> [sws_test args...]
#
# e.g. tools/run_device.sh 127.0.0.1:5555 x86_64            (emulator: no OpenCL, emu only)
#      tools/run_device.sh <phone-serial> aarch64 --require-cl --iters 10
set -euo pipefail

[[ $# -ge 2 ]] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
DEV=$1
ARCH=$2
shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=$ROOT/build/ohos-$ARCH
DIR=/data/local/tmp/harmony-gpu-test
LOG=$ROOT/build/run-${DEV//[:.]/_}-$ARCH.log

for f in sws_test cl_probe; do
    [[ -x $BIN/$f ]] || { echo "missing $BIN/$f; run tools/build_all.sh first" >&2; exit 1; }
done
hdc -t "$DEV" shell "mkdir -p $DIR"
hdc -t "$DEV" file send "$BIN/sws_test" "$DIR/sws_test" >/dev/null
hdc -t "$DEV" file send "$BIN/cl_probe" "$DIR/cl_probe" >/dev/null
hdc -t "$DEV" shell "chmod +x $DIR/sws_test $DIR/cl_probe && cd $DIR && ./cl_probe && ./sws_test $*; echo exit=\$?" |
    tr -d '\r' | tee "$LOG"
grep -q '^exit=0$' "$LOG"
