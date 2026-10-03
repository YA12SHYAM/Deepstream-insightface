#!/usr/bin/env bash
# Build for DeepStream 9.1 + CUDA 13.2 on RTX 3060 (sm_86)
set -e
cd "$(dirname "$0")"

# Platform auto-detection
HOST_ARCH="$(uname -m)"

# Auto-detect default DeepStream directory if not set
if [ -z "$DS" ]; then
    if [ -d "/opt/nvidia/deepstream/deepstream" ]; then
        DS="/opt/nvidia/deepstream/deepstream"
    else
        DS=$(ls -d /opt/nvidia/deepstream/deepstream-* 2>/dev/null | sort -V | tail -n 1 || echo "/opt/nvidia/deepstream/deepstream-9.1")
    fi
fi

# Auto-detect default CUDA directory if not set
if [ -z "$CUDA" ]; then
    if [ -d "/usr/local/cuda" ]; then
        CUDA="/usr/local/cuda"
    else
        CUDA=$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -n 1 || echo "/usr/local/cuda-13.2")
    fi
fi

# Auto-detect default GPU architecture if not set
if [ -z "$ARCH" ]; then
    if [ "$HOST_ARCH" = "aarch64" ]; then
        # Check if Orin or Xavier
        if grep -qi "orin" /proc/device-tree/model 2>/dev/null; then
            ARCH="sm_87"
        elif grep -qi "xavier" /proc/device-tree/model 2>/dev/null; then
            ARCH="sm_72"
        else
            ARCH="sm_87"
        fi
    else
        # x86_64 default (RTX 30 series: sm_86, RTX 40 series: sm_89)
        ARCH="sm_86"
    fi
fi

NVCC="${NVCC:-$CUDA/bin/nvcc}"
CXX="${CXX:-g++}"

echo "==> Target Architecture : $ARCH ($HOST_ARCH)"
echo "==> DeepStream SDK Path : $DS"
echo "==> CUDA Toolkit Path   : $CUDA"

INCS="-I$DS/sources/includes -I$CUDA/include"
RPATH="$DS/lib:$CUDA/lib64:/usr/lib/x86_64-linux-gnu/gstreamer-1.0/deepstream"
GST_CFLAGS=$(pkg-config --cflags gstreamer-1.0 glib-2.0 2>/dev/null || true)
GST_LIBS=$(pkg-config --libs gstreamer-1.0 glib-2.0 2>/dev/null || echo "-lgst -lglib-2.0")

echo "==> [1/2] Building SCRFD custom parser .so"
mkdir -p nvdsinfer_customparser_scrfd
$CXX -std=c++17 -O3 -fPIC -shared \
  -o nvdsinfer_customparser_scrfd/libnvds_infercustomparser_scrfd.so \
  files/nvdsparsebbox_scrfd.cpp files/landmark_store.cpp \
  $INCS \
  -L$DS/lib -Wl,--start-group -lnvds_infer -lnvdsgst_meta -lnvds_meta -Wl,--end-group \
  -Wl,-rpath,$RPATH

echo "==> [2/2] Building face_pipeline binary"
$NVCC -std=c++17 -O3 --compiler-options -fPIC -arch=$ARCH \
  -c -o face_matcher.o face_matcher.cu $INCS

$CXX -std=c++17 -O3 -o face_pipeline \
  custom_face_pipeline.cpp face_matcher.o \
  $INCS $GST_CFLAGS \
  -L$DS/lib -Wl,--start-group -lnvds_infer -lnvdsgst_meta -lnvds_meta -lnvdsgst_helper -Wl,--end-group \
  -L$CUDA/lib64 -lcudart \
  $GST_LIBS -lpthread \
  -Wl,-rpath,$RPATH

echo "==> Build complete"
ls -la face_pipeline nvdsinfer_customparser_scrfd/libnvds_infercustomparser_scrfd.so