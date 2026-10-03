# DeepStream-InsightFace

NVIDIA DeepStream SDK 9.1 / 8.0 / 7.1 / 7.0 / 6.4 / 6.3 configuration and real-time inference pipeline for **InsightFace (SCRFD & ArcFace / MobileFaceNet)** with custom on-device CUDA cosine similarity face matching.

Supports **x86 discrete GPUs** (RTX 30 / 40 / 50 series) and **NVIDIA Jetson** (Orin, Xavier, Nano) across USB webcams, video files, and RTSP streams.

---

### Key Improvements in This Repository

* **Hardware-Accelerated Ingestion (`nvjpegdec`)**: Zero-copy JPEG decoding on the GPU directly into `video/x-raw(memory:NVMM)` VRAM.
* **Live Webcam Stability (Zero-EIO)**: Streamlined sink synchronization (`sync=0`) to eliminate V4L2 ring buffer depletion and avoid I/O crashes on live cameras.
* **On-Device CUDA Cosine Similarity Matcher**: High-performance parallel dot-product kernel matching query faces against thousands of enrolled identities in VRAM.
* **Dynamic Bounding Box Alignment for ArcFace**: Custom PGIE probe dynamically expands SCRFD detection boxes (20% expansion + vertical offset) for optimal facial feature alignment.
* **Multi-Format Ingestion**: Auto-detects USB webcams (`/dev/video*`), video files (`file://`), and network IP cameras (`rtsp://`).
* **Platform Auto-Sensing Build**: Single-command compilation with auto-detection for x86 dGPU and Jetson architectures (`sm_86`, `sm_87`, `sm_72`).
* **Standalone Face Enrollment Utility**: Clean Python utility (`enroll_faces.py`) for compiling image collections into binary VRAM databases.

---

### Supported Platforms & Compatibility Matrix

| Platform | Supported DeepStream SDK | Target CUDA Architecture |
| :--- | :--- | :--- |
| **x86_64 Discrete GPU** (RTX 30 / 40 / 50 series, A100, L4) | DeepStream 6.3 – 9.1 | `sm_86` / `sm_89` / `sm_90` |
| **NVIDIA Jetson Orin** (Nano, NX, AGX) | DeepStream 6.4 – 8.0 (JetPack 5.1+, 6.0+) | `sm_87` |
| **NVIDIA Jetson Xavier** (NX, AGX) | DeepStream 5.1 – 6.3 (JetPack 4.6+, 5.0+) | `sm_72` |
| **NVIDIA Jetson Nano** (Original 4GB/2GB) | DeepStream 5.1 – 6.0 (JetPack 4.6) | `sm_53` |

---

### Pipeline Architecture

```
[ Input: Webcam (/dev/video0) or File (video.mp4) or RTSP ]
                           │
                           ▼
          [ v4l2src (MJPG) / uridecodebin ]
                           │
                           ▼
              [ nvjpegdec / nvvideoconvert ]
           (Decodes directly into GPU NVMM VRAM)
                           │
                           ▼
                    [ nvstreammux ]
                           │
                           ▼
          [ PGIE: SCRFD-500M Face Detector ]
                           │  (Probe: Bbox 20% expansion for ArcFace)
                           ▼
        [ SGIE: ArcFace / MobileFaceNet w600k ]
                  (Batched: up to 16 faces)
                           │  (Probe: Parallel CUDA Cosine Matcher)
                           ▼
                 [ nvvideoconvert + nvdsosd ]
              (Real-time on-screen annotation)
                           │
                           ▼
          [ Output: nveglglessink (Window) or fakesink ]
```

---

### Getting Started

#### 1. Clone the Repository
```bash
git clone https://github.com/YA12SHYAM/Deepstream-insightface.git
cd Deepstream-insightface
```

#### 2. Compile the Pipeline & Plugins
The build script automatically detects your platform (x86 vs Jetson):
```bash
./build.sh
```

*(On Jetson, specify custom environment variables if needed: `ARCH=sm_87 ./build.sh`).*

#### 3. Enroll Faces
Place reference portraits in a folder and run the enrollment utility:
```bash
python3 enroll_faces.py --dataset-dir /path/to/faces --output known_faces.bin
```

#### 4. Run the Pipeline
```bash
# Set runtime library paths
export LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export GST_PLUGIN_PATH=/usr/lib/x86_64-linux-gnu/gstreamer-1.0/deepstream:$GST_PLUGIN_PATH

# Live USB Webcam (with preview window):
./face_pipeline /dev/video0 1

# Prerecorded Video File:
./face_pipeline "file:///path/to/video.mp4" 1

# Headless / Benchmark mode:
./face_pipeline /dev/video0 0
```

---

### Documentation

Detailed documentation and guides are organized in the [`docs/`](docs/) directory:

* 📖 **[Command-Line Usage Guide](docs/USAGE.md)** — Detailed parameters, RTSP setup, and threshold tuning.
* ⚡ **[NVIDIA Jetson Setup Guide](docs/JETSON_SETUP.md)** — JetPack instructions, TensorRT engine generation on ARM64, and power modes.
* 👤 **[Face Database & Enrollment](docs/DATABASE_ENROLLMENT.md)** — Generating `known_faces.bin` and binary layout specification.
* 🛠️ **[Troubleshooting & Architecture Details](docs/TROUBLESHOOTING.md)** — Explaining V4L2 buffer starvation, EIO avoidance, and cuOSD font rendering.

---

### Examples & Visual Demos

```
[COMING SOON]
Visual media demonstrations and benchmarks will be added here:
- Live multi-face detection & recognition preview GIF / Video
- Benchmark comparison table across RTX 3060 vs Jetson Orin Nano vs Jetson AGX Orin
- High-density crowd recognition stress tests
```

---

### References & Acknowledgments

* [InsightFace](https://github.com/deepinsight/insightface) — State-of-the-art 2D/3D deep face analysis.
* [NVIDIA DeepStream SDK](https://developer.nvidia.com/deepstream-sdk) — Complete streaming analytics toolkit for AI-based multi-sensor processing.
* [DeepStream-Yolo by Marcos Luciano](https://github.com/marcoslucianops/DeepStream-Yolo) — Reference design and community standard for custom DeepStream pipelines.
