#!/usr/bin/env bash
# Sets up a desktop OpenCL runtime (PoCL, CPU device) without root, for checking the kernel
# through a real OpenCL compiler when no GPU device is at hand. Ubuntu/Debian only.
#
#   tools/setup_host_opencl.sh        # unpacks into build/pocl-root, writes build/pocl-env.sh
#   tools/hgt.py run <algo> --target host --gpu-mode opencl   # picks up build/pocl-env.sh
#
# With root, `sudo apt install pocl-opencl-icd ocl-icd-libopencl1` does the same system-wide.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEBS=$ROOT/build/pocl-debs
DEST=$ROOT/build/pocl-root
mkdir -p "$DEBS" "$DEST/vendors"
cd "$DEBS"
# Package names are Ubuntu 26.04's; adjust the LLVM major if pocl depends on another one.
apt-get download pocl-opencl-icd libpocl2t64 libpocl2-common ocl-icd-libopencl1 libhwloc15 \
    libllvm18 libclang-cpp18 libclang-common-18-dev libclang1-18 clang-18
for d in *.deb; do dpkg -x "$d" "$DEST"; done

LIB=$DEST/usr/lib/x86_64-linux-gnu
echo "$LIB/libpocl.so.2" > "$DEST/vendors/pocl.icd"
cat > "$ROOT/build/pocl-env.sh" <<EOF
export LD_LIBRARY_PATH=$LIB:$DEST/usr/lib/llvm-18/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export OCL_ICD_VENDORS=$DEST/vendors
export HGT_CL_LIB=$LIB/libOpenCL.so.1
EOF
echo "done; run: source build/pocl-env.sh"
