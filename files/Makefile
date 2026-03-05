CUDA_VER    := 12.1
CXX         := g++
NVCC        := /usr/local/cuda-$(CUDA_VER)/bin/nvcc

DS_SDK_ROOT := /opt/nvidia/deepstream/deepstream-8.0
CUDA_ROOT   := /usr/local/cuda-$(CUDA_VER)

INCS := \
    -I $(DS_SDK_ROOT)/sources/includes \
    -I $(CUDA_ROOT)/include \
    -I /usr/include/opencv4 \
    -I .

# ── Custom parser shared library ──────────────────────────────────────────────
PARSER_SRCS := nvdsparsebbox_scrfd.cpp landmark_store.cpp
PARSER_LIB  := nvdsinfer_customparser_scrfd/libnvds_infercustomparser_scrfd.so
PARSER_LIBS := \
    -shared -fPIC \
    -L$(DS_SDK_ROOT)/lib \
    -Wl,--start-group \
      -lnvds_infer -lnvdsgst_meta -lnvds_meta \
    -Wl,--end-group \
    -Wl,-rpath,$(DS_SDK_ROOT)/lib

# ── Main pipeline binary ──────────────────────────────────────────────────────
PIPELINE_SRCS_CXX  := custom_face_pipeline.cpp alignment_utils.cpp landmark_store.cpp
PIPELINE_SRCS_CUDA := face_matcher.cu
PIPELINE_OBJS_CXX  := $(PIPELINE_SRCS_CXX:.cpp=.o)
PIPELINE_OBJS_CUDA := $(PIPELINE_SRCS_CUDA:.cu=.o)
PIPELINE_OBJS      := $(PIPELINE_OBJS_CXX) $(PIPELINE_OBJS_CUDA)
PIPELINE_BIN       := face_pipeline

PIPELINE_LIBS := \
    -L$(DS_SDK_ROOT)/lib \
    -L$(CUDA_ROOT)/lib64 \
    -Wl,--start-group \
      -lnvds_infer -lnvdsgst_meta -lnvds_meta -lnvdsgst_helper \
    -Wl,--end-group \
    -Wl,-rpath,$(DS_SDK_ROOT)/lib \
    -lcudart \
    $(shell pkg-config --libs gstreamer-1.0 glib-2.0) \
    $(shell pkg-config --libs opencv4) \
    -lpthread

CXXFLAGS  := -std=c++17 -O3 -fPIC $(INCS) \
             $(shell pkg-config --cflags gstreamer-1.0 glib-2.0) \
             $(shell pkg-config --cflags opencv4)
NVCCFLAGS := -std=c++17 -O3 --compiler-options -fPIC \
             -arch=sm_86 \
             -ccbin g++-12 \
             $(INCS)

# ── Targets ───────────────────────────────────────────────────────────────────
.PHONY: all parser pipeline clean

all: parser pipeline

parser: $(PARSER_LIB)

pipeline: $(PIPELINE_BIN)

# Custom parser .so
$(PARSER_LIB): $(PARSER_SRCS)
	@mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O3 -o $@ $^ $(INCS) $(PARSER_LIBS)

# Pipeline: C++ objects
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# Pipeline: CUDA objects
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

# Link pipeline binary
$(PIPELINE_BIN): $(PIPELINE_OBJS)
	$(CXX) -std=c++17 -O3 -o $@ $^ $(PIPELINE_LIBS)

clean:
	rm -f $(PARSER_LIB) $(PIPELINE_BIN) $(PIPELINE_OBJS)
