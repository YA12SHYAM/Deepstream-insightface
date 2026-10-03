# NVIDIA Jetson Setup & Deployment Guide

This guide details compiling, optimizing, and deploying **DeepStream-InsightFace** on NVIDIA Jetson devices (Jetson Orin, Xavier, and Nano series).

---

## 1. Jetson Compatibility Matrix

| Hardware | Module Family | JetPack Supported | Target Architecture (`ARCH`) |
| :--- | :--- | :--- | :--- |
| **Jetson Orin Nano / NX / AGX** | Ampere | JetPack 5.1+, 6.0+ | `sm_87` |
| **Jetson AGX Xavier / Xavier NX** | Volta | JetPack 4.6+, 5.0+, 5.1+ | `sm_72` |
| **Jetson TX2** | Pascal | JetPack 4.x | `sm_62` |
| **Jetson Nano (original 4GB/2GB)**| Maxwell | JetPack 4.6+ | `sm_53` |

---

## 2. Building on Jetson

The repository's [`build.sh`](../build.sh) script automatically senses ARM64 hardware:

```bash
# On Jetson Orin (auto-detected):
./build.sh

# Or specify explicitly if building across custom containers:
ARCH=sm_87 \
DS=/opt/nvidia/deepstream/deepstream \
CUDA=/usr/local/cuda \
./build.sh
```

---

## 3. Rebuilding TensorRT Engines for Jetson

> [!IMPORTANT]
> **TensorRT `.engine` files are hardware-specific.**
> An `.engine` file generated on an x86 RTX 3060 will **NOT** run on an ARM64 Jetson GPU.

When deploying to Jetson for the first time:

1. **Delete any existing x86 engine files**:
   ```bash
   rm -f *.engine
   ```
2. **Launch the application once**:
   ```bash
   ./face_pipeline "file:///path/to/sample.mp4" 0
   ```
3. DeepStream's `nvinfer` will automatically detect the missing engine files, parse `det_500m_dynamic.onnx` and `w600k_mbf_dynamic.onnx`, and compile native TensorRT engines optimized for your Jetson GPU cores.
4. Subsequent runs will load the cached Jetson `.engine` files instantly.

---

## 4. Camera Ingestion on Jetson

### USB Cameras
USB cameras work out-of-the-box on Jetson via `/dev/video0`:
```bash
./face_pipeline /dev/video0 1
```

### CSI Onboard Ribbon Cameras (e.g. Raspberry Pi Camera, Sony IMX219 / IMX477)
Jetson CSI cameras use the NVIDIA Argus camera daemon rather than standard V4L2. If using a CSI sensor, replace `v4l2src` with `nvarguscamerasrc` in [`custom_face_pipeline.cpp`](../custom_face_pipeline.cpp):

```cpp
GstElement *source = gst_element_factory_make ("nvarguscamerasrc", "csi-source");
g_object_set (G_OBJECT (source), "sensor-id", 0, NULL);
```

---

## 5. Headless Execution & Power Modes

To maximize performance on Jetson before running inference:

```bash
# Set maximum clock speeds and power mode
sudo nvpmodel -m 0
sudo jetson_clocks

# Run in headless mode (no display server attached)
./face_pipeline /dev/video0 0
```
