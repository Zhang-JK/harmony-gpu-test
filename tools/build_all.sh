#!/usr/bin/env bash
# Builds the reference libswscale and the test binaries for one target.
#
#   OHOS_SDK=<sdk>/openharmony tools/build_all.sh <ffmpeg_src> <host|x86_64|aarch64>
#
# Output: build/host/sws_test, or build/ohos-<arch>/{sws_test,cl_probe}.
set -euo pipefail

[[ $# -eq 2 ]] || { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
SRC=$1
TARGET=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd)

[[ -f $ROOT/third_party/opencl-headers/opencl-headers-CL/CL/cl.h ]] ||
    git clone --depth 1 https://gitcode.com/openharmony/third_party_opencl-headers.git \
        "$ROOT/third_party/opencl-headers"

[[ -f $ROOT/build/ff-$TARGET/install/lib/libswscale.a ]] || "$ROOT/tools/build_swscale.sh" "$SRC" "$TARGET"

if [[ $TARGET == host ]]; then
    OUT=$ROOT/build/host
    cmake -S "$ROOT" -B "$OUT" -DFFMPEG_ROOT="$ROOT/build/ff-host/install"
else
    : "${OHOS_SDK:?set OHOS_SDK to the SDK 'openharmony' directory (it contains native/)}"
    OUT=$ROOT/build/ohos-$TARGET
    abi=$TARGET
    [[ $TARGET == aarch64 ]] && abi=arm64-v8a
    cmake -S "$ROOT" -B "$OUT" -DCMAKE_TOOLCHAIN_FILE="$OHOS_SDK/native/build/cmake/ohos.toolchain.cmake" \
        -DOHOS_ARCH="$abi" -DOHOS_PLATFORM=OHOS -DFFMPEG_ROOT="$ROOT/build/ff-$TARGET/install"
fi
cmake --build "$OUT" -j"$(nproc)"
echo "built $OUT"
