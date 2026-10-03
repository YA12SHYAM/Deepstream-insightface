# DeepStream InsightFace Troubleshooting Guide

This document explains common pitfalls, error signatures, and solutions when working with DeepStream, live USB webcams, and GStreamer pipelines.

---

## 1. The V4L2 Webcam `EIO` (Input/Output Error) Crash

### Symptoms
- Pipeline starts normally and streams video for 8–10 seconds.
- Suddenly terminates with:
  ```text
  v4l2src gstv4l2src.c: Failed to dequeue buffer: Input/output error (EIO)
  streaming stopped, reason error (-5)
  ```
- The preview window closes abruptly.

### Cause
The display sink had synchronization enabled (`sync=TRUE`). Live USB webcams stream according to their internal hardware clock, while GStreamer synchronizes against presentation timestamps (PTS). 

Clock jitter causes downstream display sinks to hold onto frames. The camera driver (which only manages a 4-buffer circular mmap ring) quickly exhausts all available buffers. When the webcam attempts to push the next frame into an exhausted queue, the Linux kernel triggers a buffer overflow, throwing `EIO` on the next `VIDIOC_DQBUF` ioctl.

### Solution
Disable synchronization on the display sink in [`custom_face_pipeline.cpp`](../custom_face_pipeline.cpp):
```cpp
g_object_set (G_OBJECT (sink), "sync", FALSE, NULL);
```
Since physical camera sensors already throttle capture rate to 30 FPS, `sync=FALSE` allows the display sink to render frames immediately, recycling buffers back to the driver instantly and preventing starvation.

---

## 2. Text Display Corruption: `[cuOSD Error] UTF8 to Unicode`

### Symptoms
```text
MATCH FOUND: # fiɽ ń=OG(9 c< (0.12)
[cuOSD Error] at cuosd.cpp:161 : There are some errors during converting UTF8 to Unicode.
```

### Cause
Deserialization logic in `face_matcher.cu` assumed `known_faces.bin` had interleaved records (`[name][emb][name][emb]`). Because the actual database stores all 32-byte names sequentially followed by all float32 embeddings, the reader was interpreting raw binary floating-point bytes as text strings. When cuOSD attempted to convert these random bytes into Unicode characters, the font renderer crashed.

### Solution
Ensure `init_face_database()` reads all $N$ 32-byte strings first before reading the embedding block:
```cpp
// 1. Read all names
for (int i = 0; i < num_known_faces; i++) {
    char name_buf[32];
    file.read(name_buf, 32);
    name_buf[31] = '\0';
    known_names.push_back(std::string(name_buf));
}
// 2. Read all embeddings sequentially
file.read(reinterpret_cast<char*>(h_db), num_known_faces * EMB_SIZE * sizeof(float));
```

---

## 3. Caps Negotiation Failure with Webcams: `reason not-negotiated (-4)`

### Symptoms
```text
streaming stopped, reason not-negotiated (-4)
[Bus] ERROR from v4l2-source: Internal data stream error.
```

### Cause
DeepStream neural inference engines (`nvinfer`) strictly require hardware memory buffers (`video/x-raw(memory:NVMM)`). Standard USB webcams output CPU-accessible buffers (`image/jpeg` or `video/x-raw, format=YUY2`). Without a converter to bridge CPU to GPU memory, negotiation fails.

### Solution
Use `nvjpegdec` to decode directly into GPU memory, or use `nvvideoconvert` to bridge CPU frames to NVMM:
```text
v4l2src ! capsfilter(image/jpeg) ! nvjpegdec ! nvvideoconvert ! nvstreammux
```
