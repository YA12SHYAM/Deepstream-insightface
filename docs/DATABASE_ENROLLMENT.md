# Face Database & Enrollment Guide

This guide describes how to enroll identities into the binary database (`known_faces.bin`) used by the CUDA cosine matcher.

---

## 1. Quick Enrollment using `enroll_faces.py`

Use the provided [`enroll_faces.py`](../enroll_faces.py) utility to enroll identities from images.

### Folder Structure 1: Person Subfolders (Recommended)
```
faces_dataset/
├── alice/
│   ├── photo1.jpg
│   └── photo2.jpg
├── bob/
│   └── portrait.jpg
└── shyam/
    ├── angle1.jpg
    └── angle2.jpg
```
When multiple photos are provided for a person, their embedding vectors are automatically averaged and normalized for higher recognition accuracy.

### Folder Structure 2: Flat Images
```
faces_dataset/
├── alice.jpg
├── bob.png
└── shyam.jpg
```

### Run Enrollment Command:
```bash
python3 enroll_faces.py --dataset-dir /path/to/faces_dataset --output known_faces.bin
```

---

## 2. Binary Format Specification

`known_faces.bin` is a compact binary file engineered for single-pass loading directly into GPU VRAM:

```
┌────────────────────────────────────────────────────────┐
│ Header: int32 num_faces (4 bytes)                     │
├────────────────────────────────────────────────────────┤
│ Names: char[32] * num_faces (32 bytes per person)      │
│   e.g. "shyam\0.............................."         │
├────────────────────────────────────────────────────────┤
│ Embeddings: float32[512] * num_faces (2048B per person)│
│   e.g. [0.034, -0.128, 0.450, ..., 512 floats]         │
└────────────────────────────────────────────────────────┘
```

**Total file size**:
$$\text{Size} = 4 + (N \times 32) + (N \times 512 \times 4) \text{ bytes}$$

---

## 3. How the GPU Matcher Consumes the Database

In [`face_matcher.cu`](../face_matcher.cu):

1. **Host Allocation**: `init_face_database()` opens `known_faces.bin`, reads the count $N$, extracts the $N$ names into a CPU string array, and reads all $N \times 512$ floats into host RAM.
2. **Device Upload**: The $N \times 512$ float array is pushed into GPU memory via `cudaMemcpy(..., cudaMemcpyHostToDevice)`.
3. **Parallel Cosine Similarity**: For each detected face query vector $Q$, a CUDA grid is launched:
   $$\text{Score}_i = \frac{Q \cdot D_i}{\|Q\| \|D_i\|}$$
   Where $D_i$ is the $i$-th enrolled face vector in VRAM.
4. **Result**: The index with the highest score $\ge \text{MATCH\_THRESHOLD}$ is returned and rendered onto the screen.
