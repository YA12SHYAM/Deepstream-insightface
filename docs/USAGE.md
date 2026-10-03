# Usage Guide & Command-Line Reference

This guide covers running, configuring, and tuning the **DeepStream-InsightFace** pipeline for live cameras, video files, and network RTSP streams.

---

## 1. Command Syntax

```bash
./face_pipeline <source> <display_mode>
```

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `<source>` | String | Path to V4L2 device node (`/dev/video0`), file URI (`file:///path/to/video.mp4`), or RTSP URI (`rtsp://ip:port/stream`) |
| `<display_mode>` | Integer | `1` = Display window (`nveglglessink`), `0` = Headless / benchmark mode (`fakesink`) |

---

## 2. Running on Different Video Sources

### A. Live USB Webcam (Hardware Decoded via `nvjpegdec`)
Automatically detected when the source begins with `/dev/video`:
```bash
# Display on desktop
./face_pipeline /dev/video0 1

# Headless / Benchmark
./face_pipeline /dev/video0 0

# Different camera index (e.g. external USB cam)
./face_pipeline /dev/video1 1
```

### B. Prerecorded Video Files
Requires standard `file://` URI prefix:
```bash
./face_pipeline "file:///home/shyam/projects/Deepstream-insightface/input_test_video.mp4" 1
```

### C. Live RTSP IP Camera Streams
Requires standard `rtsp://` URI prefix:
```bash
./face_pipeline "rtsp://admin:password@192.168.1.100:554/h264Preview_01_main" 1
```

---

## 3. Environment Setup

Before running, ensure DeepStream and CUDA runtime libraries are on your library path:

```bash
export LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export GST_PLUGIN_PATH=/usr/lib/x86_64-linux-gnu/gstreamer-1.0/deepstream:$GST_PLUGIN_PATH
```

Tip: Add these lines to your `~/.bashrc` to make them permanent.

---

## 4. Fine-Tuning Recognition Sensitivity

Face recognition matching sensitivity is controlled in [`face_matcher.cu`](../face_matcher.cu):

```cpp
#define MATCH_THRESHOLD 0.45f
```

- **Increase threshold (e.g., `0.55f`)**: Reduces false positives; faces must be more closely matched to be identified.
- **Decrease threshold (e.g., `0.38f`)**: Increases recall; identifies faces under harder angles or motion blur, but may increase false alarms.

After editing `MATCH_THRESHOLD`, recompile:
```bash
./build.sh
```

---

## 5. Pipeline Stages & Metadata Flow

```
1. Ingestion:      v4l2src / uridecodebin
                   └─ Hardware decoded via nvjpegdec / nvv4l2decoder directly into GPU VRAM (NVMM)
2. Batching:       nvstreammux paces live streams with batched push timeout
3. Face Detection: PGIE (nvinfer) runs SCRFD-500M and extracts bounding boxes & 5 landmarks
4. Alignment Box:  PGIE src probe expands bbox by 20% with vertical shift for optimal ArcFace crop
5. Recognition:    SGIE (nvinfer) batches up to 16 detected faces simultaneously into MobileFaceNet
6. GPU Matching:   SGIE src probe executes parallel CUDA dot-product kernel against known_faces.bin
7. Annotation:     nvdsosd renders names and confidence scores onto screen
8. Output:         nveglglessink displays preview window with sync=0
```
