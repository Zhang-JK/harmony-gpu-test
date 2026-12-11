#!/usr/bin/env bash
# Builds a minimal static libavutil + libswscale from an ohos_ffmpeg checkout, used only as the
# bit-exact reference the extracted prototype and the OpenCL kernel are checked against.
#
#   OHOS_SDK=<sdk>/openharmony tools/build_swscale.sh <ffmpeg_src> <host|x86_64|aarch64>
#
# Installs to build/ff-<target>/install.
set -euo pipefail

[[ $# -eq 2 ]] || { sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
SRC=$(realpath "$1")
TARGET=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$ROOT/build/ff-$TARGET

MIN=(--disable-everything --disable-avcodec --disable-avformat --disable-avdevice --disable-avfilter
     --disable-swresample --enable-swscale --enable-static --disable-shared --disable-doc
     --disable-programs --disable-stripping --disable-x86asm --disable-autodetect)

cross=()
cflags="-O2 -g -fPIC"
case $TARGET in
    # GCC >= 14 makes this an error; the fork's libavutil/dns_cache.c trips it.
    host) cflags="$cflags -Wno-error=incompatible-pointer-types" ;;
    x86_64|aarch64)
        : "${OHOS_SDK:?set OHOS_SDK to the SDK 'openharmony' directory (it contains native/)}"
        LLVM=$OHOS_SDK/native/llvm/bin
        CC=$LLVM/$TARGET-linux-ohos-clang
        cross=(--enable-cross-compile --target-os=openharmony --arch="$TARGET" --cc="$CC" --ld="$CC"
               --ar="$LLVM/llvm-ar" --nm="$LLVM/llvm-nm" --ranlib="$LLVM/llvm-ranlib"
               --sysroot="$OHOS_SDK/native/sysroot" --host-cc=cc --host-ld=cc --host-os=linux)
        # Same reason as harmony-media-benchmark/tools/build_ffmpeg.sh: swscale's x86 inline asm
        # miscompiles with the OHOS clang.
        [[ $TARGET == x86_64 ]] && cross+=(--disable-inline-asm)
        [[ $TARGET == aarch64 ]] && cross+=(--enable-neon)
        cflags="-DOHOS_NDK -D__MUSL__=1 $cflags"
        ;;
    *) echo "unknown target $TARGET" >&2; exit 1 ;;
esac

mkdir -p "$BUILD"
cd "$BUILD"
"$SRC/configure" --prefix="$BUILD/install" "${MIN[@]}" "${cross[@]}" --extra-cflags="$cflags" > cfg.log 2>&1 \
    || { tail -n 20 cfg.log; exit 1; }
make -j"$(nproc)" > make.log 2>&1 || { tail -n 40 make.log; exit 1; }
make install >> make.log 2>&1
echo "installed to $BUILD/install"
