#!/usr/bin/env bash
# Build every C++ lab for whichever GPU toolchain is on this machine.
#   NVIDIA: nvcc,  arch from nvidia-smi  (T4 -> sm_75, A100 -> sm_80, H100 -> sm_90)
#   AMD:    hipcc, arch from rocminfo     (V710 -> gfx1101, MI300X -> gfx942)
# Binaries land in labs/bin/<backend>/. Optional: CUTLASS example if $CUTLASS_DIR is set.
set -euo pipefail
cd "$(dirname "$0")"

if command -v nvcc >/dev/null 2>&1; then
  BACKEND=cuda
  # Capture first, then parse: with pipefail, `tool | head -1` fails when head closes the pipe early.
  CAPS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
  CC_RAW=${CAPS%%$'\n'*}
  ARCH=${ARCH:-"sm_${CC_RAW/./}"}
  CXX="nvcc -O3 -std=c++17 -arch=${ARCH} -lineinfo"   # -lineinfo: Nsight Compute can map metrics to source lines
  BLAS=-lcublas
elif command -v hipcc >/dev/null 2>&1; then
  BACKEND=hip
  INFO=$(rocminfo)
  ARCH=${ARCH:-$(grep -o -m1 'gfx[0-9a-f]\+' <<<"$INFO")}
  # -munsafe-fp-atomics: use hardware float atomics instead of compare-and-swap loops
  CXX="hipcc -O3 -std=c++17 --offload-arch=${ARCH} -munsafe-fp-atomics -x hip"
  BLAS=-lhipblas
else
  echo "Neither nvcc nor hipcc found" >&2
  exit 1
fi

OUT="bin/${BACKEND}"
mkdir -p "$OUT"
echo "backend=${BACKEND} arch=${ARCH}"
$CXX 01_bandwidth/bandwidth.cu -o "$OUT/bandwidth"
$CXX 02_reduction/reduction.cu -o "$OUT/reduction"
$CXX 03_matmul/matmul.cu $BLAS -o "$OUT/matmul"
$CXX 06_wavefront/wavefront.cu -o "$OUT/wavefront"
if [ "$BACKEND" = hip ] && [[ "$ARCH" == gfx1* ]]; then
  # RDNA can run wave64 too: build the same sources for 64-lane wavefronts (the CDNA/MI300X width).
  $CXX -mwavefrontsize64 -DLAB_WAVE64 06_wavefront/wavefront.cu -o "$OUT/wavefront_w64"
  $CXX -mwavefrontsize64 -DLAB_WAVE64 02_reduction/reduction.cu -o "$OUT/reduction_w64"
fi
LTLIB=$([ "$BACKEND" = cuda ] && echo -lcublasLt || echo -lhipblaslt)
$CXX 05_blaslt/blaslt_search.cu $LTLIB -o "$OUT/blaslt_search" || echo "WARNING: blaslt_search not built (library missing?)"
# Keep the device assembly of the GEMM so you can read it (SASS on NVIDIA, AMDGCN ISA on AMD).
if [ "$BACKEND" = cuda ]; then
  cuobjdump -sass "$OUT/matmul" > "$OUT/matmul.sass" 2>/dev/null || true
  if [ -n "${CUTLASS_DIR:-}" ] && [ -d "$CUTLASS_DIR/include" ]; then
    $CXX -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" 04_cutlass/cutlass_gemm.cu -lcublas -o "$OUT/cutlass_gemm"
  fi
else
  mkdir -p "$OUT/isa"
  hipcc -O3 -std=c++17 --offload-arch="${ARCH}" -x hip --save-temps -c 03_matmul/matmul.cu -o "$OUT/isa/matmul.o" \
    >/dev/null 2>&1 || true
  mv ./*.s "$OUT/isa/" 2>/dev/null || true
  rm -f ./*.bc ./*.cui ./*.hipfb ./*.o ./*.out ./*.hipi ./*.hsaco ./*.ll 2>/dev/null || true
fi
ls -la "$OUT"
