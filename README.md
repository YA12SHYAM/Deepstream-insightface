# Deepstream InsightFace

![Language](https://img.shields.io/badge/Language-C%2B%2B%20%7C%20Python%20%7C%20CUDA-blue)
![License](https://img.shields.io/badge/License-MIT-green)

Deepstream support for InsightFace models, enabling both **face detection** and **face recognition** using NVIDIA Deepstream pipeline. This project leverages GPU acceleration through CUDA and provides high-performance inference for real-time face analysis applications.

## 📋 Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage Guide](#usage-guide)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- **Face Detection**: Real-time face detection using InsightFace detection models
- **Face Recognition**: Fast face recognition and feature extraction
- **GPU Accelerated**: Optimized for NVIDIA GPUs with CUDA support
- **Deepstream Integration**: Seamless integration with NVIDIA Deepstream SDK
- **High Performance**: Efficient pipeline designed for production environments
- **Multi-Model Support**: Support for various InsightFace model architectures

## 📦 Prerequisites

### System Requirements

- **NVIDIA GPU**: NVIDIA GPU with CUDA Compute Capability 5.0 or higher
- **CUDA**: CUDA Toolkit 11.0 or higher
- **cuDNN**: cuDNN 8.0 or higher
- **OS**: Ubuntu 18.04, 20.04, or 22.04 LTS
- **Memory**: Minimum 4GB VRAM, 8GB+ recommended for optimal performance

### Software Requirements

- **NVIDIA DeepStream SDK**: Version 6.0 or higher
- **GStreamer**: 1.14 or higher
- **CMake**: 3.10 or higher
- **Python**: 3.6 or higher (for Python utilities)
- **OpenCV**: 4.0 or higher (optional, for preprocessing)

## 🚀 Installation

### 1. Install NVIDIA DeepStream SDK

```bash
# Install from NVIDIA repository
# Follow instructions at: https://docs.nvidia.com/deepstream/6.0/dev-guide/text/DS_Quickstart.html

# Quick install for Ubuntu 20.04:
wget https://repo.download.nvidia.com/ai-deepstream/Deepstream-SDK-DeepStream_6.0-amd64.deb
sudo apt-get install ./Deepstream-SDK-DeepStream_6.0-amd64.deb
```

### 2. Clone the Repository

```bash
git clone https://github.com/YA12SHYAM/Deepstream-insightface.git
cd Deepstream-insightface
```

### 3. Install Dependencies

```bash
# For Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    python3-dev \
    python3-pip \
    libgstreamer1.0-0 \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libcuda1

# Install Python dependencies
pip3 install -r requirements.txt
```

### 4. Download InsightFace Models

```bash
# Create models directory
mkdir -p models

# Download detection and recognition models
cd models

# Detection model example (RetinaFace)
wget https://github.com/deepinsight/insightface/releases/download/v0.7/detection_mobilenet0.25_best.tar
tar -xf detection_mobilenet0.25_best.tar

# Recognition model example (ArcFace)
wget https://github.com/deepinsight/insightface/releases/download/v0.7/recognition_arcface_mxnet.tar
tar -xf recognition_arcface_mxnet.tar

cd ..
```

### 5. Build the Project

```bash
# Create build directory
mkdir -p build
cd build

# Configure and build
cmake ..
make -j$(nproc)

# Optional: Install to system path
sudo make install
```

## 📖 Usage Guide

### Basic Face Detection

```bash
# Run face detection on video file
./deepstream-insightface-detect \
    --input /path/to/video.mp4 \
    --model models/detection_model \
    --output output_video.mp4
```

### Face Recognition

```bash
# Run face recognition pipeline
./deepstream-insightface-recognize \
    --input /path/to/video.mp4 \
    --detection-model models/detection_model \
    --recognition-model models/recognition_model \
    --output output_video.mp4
```

### Real-time Webcam Processing

```bash
# Process live webcam feed
./deepstream-insightface-detect \
    --input /dev/video0 \
    --model models/detection_model \
    --display
```

### Python Interface

```python
from deepstream_insightface import DeepstreamInsightFace

# Initialize pipeline
pipeline = DeepstreamInsightFace(
    detection_model='models/detection_model',
    recognition_model='models/recognition_model',
    gpu_id=0
)

# Process video
results = pipeline.process_video('input_video.mp4')

# Access results
for frame_num, detections in results.items():
    for detection in detections:
        print(f"Face detected at: {detection['bbox']}")
        print(f"Recognition confidence: {detection['confidence']}")
```

## ⚙️ Configuration

### Configuration File

Create a `config.txt` or `config.yml` in the project root:

```yaml
# Deepstream Configuration
deepstream:
  gpu_id: 0
  batch_size: 1
  interval: 0

# Detection Configuration
detection:
  model_path: models/detection_model
  threshold: 0.5
  backend: tensorrt

# Recognition Configuration
recognition:
  model_path: models/recognition_model
  threshold: 0.5
  backend: tensorrt

# Input/Output
pipeline:
  input_source: file:///path/to/video.mp4
  output_sink: file:///path/to/output.mp4
  display: false
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|----------|
| `gpu_id` | GPU device ID to use | 0 |
| `batch_size` | Batch size for inference | 1 |
| `detection_threshold` | Confidence threshold for detection | 0.5 |
| `recognition_threshold` | Confidence threshold for recognition | 0.5 |
| `input_source` | Input video/stream source | - |
| `output_sink` | Output video sink | - |
| `display` | Display output on screen | false |

## 📁 Project Structure

```
Deepstream-insightface/
├── README.md                  # This file
├── CMakeLists.txt            # CMake configuration
├── requirements.txt          # Python dependencies
├── models/                   # Model storage directory
│   ├── detection/
│   └── recognition/
├── src/                      # C++ source files
│   ├── main.cpp
│   ├── detection.cpp
│   ├── recognition.cpp
│   └── deepstream_pipeline.cpp
├── include/                  # C++ header files
│   ├── detection.h
│   ├── recognition.h
│   └── deepstream_pipeline.h
├── python/                   # Python utilities
│   ├── deepstream_insightface.py
│   ├── utils.py
│   └── config_parser.py
├── configs/                  # Configuration files
│   ├── config_example.yml
│   └── gstreamer_config.txt
└── scripts/                  # Helper scripts
    ├── download_models.sh
    └── setup_environment.sh
```

## 🔧 Troubleshooting

### Common Issues and Solutions

#### Issue: CUDA not found

```bash
# Verify CUDA installation
nvcc --version

# Set CUDA environment variables
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

#### Issue: DeepStream SDK not found

```bash
# Verify DeepStream installation
ls /opt/nvidia/deepstream/

# Add to environment
export DEEPSTREAM_SDK_PATH=/opt/nvidia/deepstream/deepstream-6.0
```

#### Issue: Out of memory errors

```bash
# Reduce batch size in configuration
batch_size: 1

# Reduce model input resolution
input_height: 416
input_width: 416
```

#### Issue: Low FPS performance

```bash
# Optimize pipeline:
# 1. Enable TensorRT optimization
backend: tensorrt

# 2. Use appropriate batch size
batch_size: 8

# 3. Enable GPU optimization
gpu_optimization: true
```

### Debug Mode

```bash
# Run with debug logging
./deepstream-insightface-detect \
    --input video.mp4 \
    --model models/detection_model \
    --debug
    --log-level DEBUG
```

## 📝 Example Use Cases

### 1. Video Surveillance

```bash
./deepstream-insightface-recognize \
    --input rtsp://camera_ip:554/stream \
    --detection-model models/detection_model \
    --recognition-model models/recognition_model \
    --output rtsp://output_server:554/stream
```

### 2. Batch Processing

```bash
# Process multiple videos
for video in videos/*.mp4; do
    ./deepstream-insightface-detect \
        --input "$video" \
        --model models/detection_model \
        --output "results/$(basename $video)"
done
```

### 3. Real-time Analytics

```python
from deepstream_insightface import DeepstreamInsightFace
import json

pipeline = DeepstreamInsightFace(
    detection_model='models/detection_model',
    recognition_model='models/recognition_model'
)

# Process live stream
results = pipeline.process_stream('rtsp://camera_ip/stream')

# Save analytics
with open('analytics.json', 'w') as f:
    json.dump(results, f)
```

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📚 Additional Resources

- [NVIDIA DeepStream Documentation](https://docs.nvidia.com/deepstream/)
- [InsightFace GitHub Repository](https://github.com/deepinsight/insightface)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [GStreamer Documentation](https://gstreamer.freedesktop.org/documentation/)

## ❓ FAQ

**Q: What models are supported?**
A: The project supports InsightFace models including RetinaFace for detection and ArcFace for recognition. Other compatible models can be adapted.

**Q: Can I run this on CPU?**
A: While technically possible, the project is optimized for GPU execution. CPU mode will be significantly slower.

**Q: How do I measure performance?**
A: Enable profiling with `--profile` flag to get FPS and latency metrics.

**Q: Can I use custom models?**
A: Yes, follow the ONNX model conversion process and update the configuration accordingly.

## 📧 Contact & Support

For issues, feature requests, or questions:
- Open an [issue](https://github.com/YA12SHYAM/Deepstream-insightface/issues)
- Check existing discussions or start a new one
- Refer to the troubleshooting section above

---

**Last Updated**: June 2026
