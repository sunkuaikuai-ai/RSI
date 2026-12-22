#!/bin/bash
set -eux

# 用法: bash generate_manylinux.sh <input_dir> <output_dir>
INPUT_DIR=${1:-repaired}
OUTPUT_DIR=${2:-output}

if ! command -v auditwheel >/dev/null 2>&1; then
    pip install auditwheel
fi
# 系统自带 patchelf 可能版本过低(如 0.12)，auditwheel 需要 >= 0.14
if ! command -v patchelf >/dev/null 2>&1 || [ "$(patchelf --version | grep -oP '\d+\.\d+' | head -n1 | tr -d '.')" -lt 14 ]; then
    pip install "patchelf>=0.14"
fi

TORCH_PATH=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")
export LD_LIBRARY_PATH=${TORCH_PATH}/lib:$LD_LIBRARY_PATH

PLATFORM="manylinux_$(ldd --version | awk '{print $NF}' | head -n1 | tr '.' '_')_x86_64"

mkdir -p ${OUTPUT_DIR}

auditwheel repair --plat ${PLATFORM} --strip \
  --exclude libgalaxyhip.so.5 \
  --exclude libMIOpen.so.1 \
  --exclude librccl.so.1 \
  --exclude libhipblas.so.0 \
  --exclude libhipfft.so \
  --exclude libhiprand.so.1 \
  --exclude libhipsolver.so.0 \
  --exclude libhipsparse.so.0 \
  --exclude libhipnn.so \
  --exclude librocblas.so.0 \
  --exclude librocsolver.so.0 \
  --exclude librocfft.so.0 \
  --exclude librocrand.so.1 \
  --exclude librocsparse.so.0 \
  --exclude librocm_smi64.so.2 \
  --exclude librocfft-device-0.so.0 \
  --exclude librocfft-device-1.so.0 \
  --exclude librocfft-device-2.so.0 \
  --exclude librocfft-device-3.so.0 \
  --exclude libc10.so \
  --exclude libc10_hip.so \
  --exclude libtorch_cpu.so \
  --exclude libtorch_hip.so \
  --exclude libtorch_python.so \
  --exclude libtorch.so \
  --exclude libtorchaudio_ffmpeg4.so \
  --exclude libtorchaudio_ffmpeg5.so \
  --exclude libtorchaudio_ffmpeg6.so \
  --exclude libtorchaudio.so \
  --exclude libtorchaudio_sox.so \
  --exclude _torchaudio_ffmpeg4.so \
  --exclude _torchaudio_ffmpeg5.so \
  --exclude _torchaudio_ffmpeg6.so \
  --exclude _torchaudio.so \
  --exclude _torchaudio_sox.so \
  --exclude libavcodec.so.58 \
  --exclude libavcodec.so.59 \
  --exclude libavcodec.so.60 \
  --exclude libavdevice.so.58 \
  --exclude libavdevice.so.59 \
  --exclude libavdevice.so.60 \
  --exclude libavfilter.so.7 \
  --exclude libavfilter.so.8 \
  --exclude libavfilter.so.9 \
  --exclude libavformat.so.58 \
  --exclude libavformat.so.59 \
  --exclude libavformat.so.60 \
  --exclude libavutil.so.56 \
  --exclude libavutil.so.57 \
  --exclude libavutil.so.58 \
  --exclude libsox.so \
  --exclude libomp.so \
  --exclude libhipblaslt.so.0 \
  --exclude libhipblas.so.2 \
  --exclude libhipfft.so.0 \
  --exclude libhipsparse.so.1 \
  --exclude librocblas.so.4 \
  --exclude librocsparse.so.1 \
  --exclude 'libmpi*' \
  --exclude 'libpmix*' \
  --exclude 'libshca*' \
  --exclude 'libxscale*' \
  --exclude 'libhsa-runtime64*' \
  --exclude 'libibverbs*' \
  --exclude 'libnl*' \
  --exclude 'librocm*' \
  --exclude 'libnuma*' \
  --exclude 'libmlx*' \
  -w ${OUTPUT_DIR}/ ${INPUT_DIR}/*.whl
