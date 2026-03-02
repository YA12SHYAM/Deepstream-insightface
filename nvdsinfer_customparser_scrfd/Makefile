CUDA_VER:=12.1
CXX:= g++
SRCS:= nvdsparsebbox_scrfd.cpp

# Updated to point to the actual DeepStream 8.0 path found on your system
DS_SDK_ROOT:= /opt/nvidia/deepstream/deepstream-8.0

INCS:= -I $(DS_SDK_ROOT)/sources/includes \
       -I /usr/local/cuda-$(CUDA_VER)/include

LIBS:= -shared -fPIC \
       -L$(DS_SDK_ROOT)/lib \
       -Wl,--start-group \
         -lnvds_infer \
         -lnvdsgst_meta \
         -lnvds_meta \
       -Wl,--end-group \
       -Wl,-rpath,$(DS_SDK_ROOT)/lib

TARGET_LIB:= libnvds_infercustomparser_scrfd.so

all: $(TARGET_LIB)

$(TARGET_LIB): $(SRCS)
	$(CXX) -std=c++17 -o $@ $^ $(INCS) $(LIBS) -fPIC -O3

clean:
	rm -rf $(TARGET_LIB)