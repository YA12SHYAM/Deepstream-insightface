# DeepStream-InsightFace

NVIDIA DeepStream SDK pipeline for real-time face detection (**InsightFace SCRFD-500M**) and recognition (**ArcFace / MobileFaceNet w600k**) with an on-device CUDA cosine-similarity matcher.

Supports **x86_64 discrete GPUs** and **NVIDIA Jetson** (Orin, Xavier, Nano) across USB webcams (`/dev/video*`), video files (`file://`), and network streams (`rtsp://`).

---

### Key Features

* **GPU JPEG & Video Ingestion:** Uses `nvjpegdec` (with automatic `jpegdec` fallback) for V4L2 MJPG webcams and `uridecodebin` for file/RTSP inputs, feeding `video/x-raw(memory:NVMM)` into `nvstreammux`.
* **Webcam Ring-Buffer Stability:** Runs the display/benchmark sink with `sync=FALSE` to prevent V4L2 4-buffer ring starvation and `VIDIOC_DQBUF` `EIO` crashes after ~8–10 seconds on live cameras.
* **Custom C++ SCRFD Parser (`files/nvdsparsebbox_scrfd.cpp`):** Parses explicit-batch `[1, N, C]` TensorRT outputs across strides `8`, `16`, and `32`, applies greedy NMS (`iouThresh = 0.4`), and stores 5-point landmarks in `LandmarkStore`.
* **SGIE BBox Framing Probe:** Expands PGIE detection boxes by 20% and shifts vertically by 8% before batched SGIE (`batch-size=16`) inference on `w600k_mbf_dynamic.onnx`.
* **CUDA Cosine Similarity Matcher (`face_matcher.cu`):** Loads `known_faces.bin` into GPU VRAM at startup and runs `cosine_similarity_kernel` against enrolled 512-D embeddings.
* **Auto-Sensing Build (`build.sh`):** Detects `x86_64` (`sm_86`) vs. `aarch64` Jetson Orin (`sm_87`) / Xavier (`sm_72`) and builds both `libnvds_infercustomparser_scrfd.so` and `face_pipeline`.

---

### Active Source Layout

| Component | Active File | Notes |
| :--- | :--- | :--- |
| Main C++ GStreamer pipeline | `custom_face_pipeline.cpp` | Compiled into `./face_pipeline` by `build.sh` |
| SCRFD custom bbox parser | `files/nvdsparsebbox_scrfd.cpp`, `files/landmark_store.cpp` | Compiled into `nvdsinfer_customparser_scrfd/libnvds_infercustomparser_scrfd.so` |
| CUDA embedding matcher | `face_matcher.cu`, `face_matcher.h` | `cosine_similarity_kernel` (`EMB_SIZE = 512`, `MATCH_THRESHOLD = 0.45f`) |
| PGIE / SGIE configs | `config_infer_scrfd_500m.txt`, `config_infer_sgie_w600k.txt` | TensorRT FP32 configs (`batch-size=1` PGIE, `batch-size=16` SGIE) |
| Face enrollment utility | `enroll_faces.py` | Builds `known_faces.bin` via ONNX Runtime (or OpenCV DNN fallback) |

> **Note:** ONNX models (`*.onnx`), sample videos (`*.mp4`), and `known_faces.bin` are tracked with Git LFS. Delete any x86 `.engine` files before running on Jetson so TensorRT rebuilds engines for the local GPU.

---

### Pipeline Architecture

```
[ Input: /dev/video* (MJPG) | file:// | rtsp:// ]
                       │
                       ▼
      [ v4l2src + nvjpegdec | uridecodebin ]
            (into memory:NVMM buffers)
                       │
                       ▼
                 [ nvstreammux ]
                       │
                       ▼
    [ PGIE: SCRFD-500M (det_500m_dynamic.onnx) ]
       └─ Custom C++ Parser + Greedy NMS
       └─ Probe: +20% bbox expansion, +8% Y-shift
                       │
                       ▼
    [ SGIE: MobileFaceNet (w600k_mbf_dynamic.onnx) ]
       └─ Batched up to 16 faces (3x112x112)
       └─ Probe: CUDA cosine similarity matcher
                       │
                       ▼
            [ nvvideoconvert + nvdsosd ]
                       │
                       ▼
      [ nveglglessink (1) or fakesink (0), sync=FALSE ]
```

---

### Getting Started

```bash
git clone https://github.com/YA12SHYAM/Deepstream-insightface.git
cd Deepstream-insightface

# 1. Build parser .so and face_pipeline binary
./build.sh                  # or ARCH=sm_87 ./build.sh

# 2. Enroll reference faces into known_faces.bin
python3 enroll_faces.py --dataset-dir /path/to/faces --output known_faces.bin

# 3. Set runtime paths & run
export LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export GST_PLUGIN_PATH=/usr/lib/x86_64-linux-gnu/gstreamer-1.0/deepstream:$GST_PLUGIN_PATH

./face_pipeline /dev/video0 1                 # Live USB webcam with display
./face_pipeline "file:///path/to/video.mp4" 1 # Video file
./face_pipeline "rtsp://ip:port/stream" 0     # RTSP stream headless
```

---

### Documentation

* **[Command-Line Usage Guide](docs/USAGE.md)** — Parameters, RTSP usage, and threshold tuning.
* **[NVIDIA Jetson Setup Guide](docs/JETSON_SETUP.md)** — JetPack architecture flags and TensorRT `.engine` regeneration.
* **[Face Database & Enrollment](docs/DATABASE_ENROLLMENT.md)** — `known_faces.bin` binary layout and enrollment script details.
* **[Troubleshooting & Architecture Details](docs/TROUBLESHOOTING.md)** — Root causes for V4L2 `EIO` buffer starvation, NVMM caps negotiation (`-4`), and cuOSD binary parsing bugs.

---

### Known Limitations & Planned Improvements

1. **Single-stream PGIE (`batch-size=1`):** `nvstreammux` and `config_infer_scrfd_500m.txt` currently target single-source ingestion (`sink_0`). Multi-camera scaling requires dynamic `nvstreammux` source addition/removal and batched PGIE TensorRT profiles.
2. **Hardcoded SCRFD-500M anchor layout (`NUM_ANCHORS = 2`):** `files/nvdsparsebbox_scrfd.cpp` assumes the 2-anchor-per-cell layout and blob names of `det_500m_dynamic.onnx`; supporting 1-anchor variants (`det_500m` vs. `buffalo_s`) requires deriving anchors-per-cell dynamically from `inferDims` / grid dimensions.
3. **Query embedding Host↔Device transfer:** `recognize_face_gpu()` in `face_matcher.cu` currently copies the 512-float embedding from host to device (`cudaMemcpy`) before launching the kernel rather than consuming `out_buf_ptrs_dev[0]` directly in VRAM.
4. **Alignment & keypoint blob wiring:** Currently uses bbox expansion (+20% / +8% Y-shift) for SGIE crops rather than 5-point similarity-transform warping (`cv::warpAffine`), and `config_infer_scrfd_500m.txt` uses `449/474/499_batched` while the parser checks `447/472/497_batched` (safely skipped today).
5. **Repo hygiene & legacy files:** Trim legacy commented blocks in `custom_face_pipeline.cpp` (lines 1–477) and duplicate/older files under `nvdsinfer_customparser_scrfd/` and `files/` on the next local build cycle.

---

### References

* [InsightFace](https://github.com/deepinsight/insightface)
* [NVIDIA DeepStream SDK](https://developer.nvidia.com/deepstream-sdk)
* [DeepStream-Yolo by Marcos Luciano](https://github.com/marcoslucianops/DeepStream-Yolo)