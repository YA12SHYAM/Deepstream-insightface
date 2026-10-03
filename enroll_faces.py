#!/usr/bin/env python3
"""
enroll_faces.py
Face Enrollment Utility for DeepStream-InsightFace

Extracts 512-d normalized face embeddings from portrait images using the
ArcFace/MobileFaceNet ONNX model (w600k_mbf_dynamic.onnx) and builds the
binary database (known_faces.bin) for real-time CUDA face matching.

Binary Format:
  [4 bytes]                 int32 num_faces
  [num_faces * 32 bytes]    char names[num_faces][32] (null-terminated)
  [num_faces * 2048 bytes]  float32 embeddings[num_faces][512] (L2-normalized)

Usage:
  python3 enroll_faces.py --dataset-dir /path/to/faces --output known_faces.bin
"""

import os
import glob
import struct
import argparse
import numpy as np
import cv2

try:
    import onnxruntime as ort
except ImportError:
    ort = None

DEFAULT_MODEL = "w600k_mbf_dynamic.onnx"
DEFAULT_OUTPUT = "known_faces.bin"


def preprocess_face(img, target_size=(112, 112)):
    """
    Replicates DeepStream SGIE preprocessing:
      RGB color format
      Resize to 112x112
      net-scale-factor=0.0078125, offsets=127.5;127.5;127.5
      Math: (pixel - 127.5) * 0.0078125
      NCHW layout: (1, 3, 112, 112)
    """
    if img is None:
        return None
    # 1. BGR to RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # 2. Resize
    resized = cv2.resize(rgb, target_size)
    # 3. Normalize
    norm = (resized.astype(np.float32) - 127.5) * 0.0078125
    # 4. HWC to CHW
    chw = np.transpose(norm, (2, 0, 1))
    # 5. Add batch dimension
    return np.expand_dims(chw, axis=0)


def extract_embedding_ort(session, input_name, img_tensor):
    outputs = session.run(None, {input_name: img_tensor})
    embedding = outputs[0].flatten().astype(np.float32)
    # L2 normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def extract_embedding_cv(net, img_tensor):
    net.setInput(img_tensor)
    output = net.forward()
    embedding = output.flatten().astype(np.float32)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def build_database(dataset_dir, model_path, output_path):
    print(f"==> Loading embedding model: {model_path}")
    use_ort = False
    session = None
    input_name = None
    net = None

    if ort is not None and os.path.exists(model_path):
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        available = ort.get_available_providers()
        selected = [p for p in providers if p in available]
        session = ort.InferenceSession(model_path, providers=selected)
        input_name = session.get_inputs()[0].name
        use_ort = True
        print(f"    Inference backend: ONNXRuntime ({selected})")
    elif os.path.exists(model_path):
        net = cv2.dnn.readNetFromONNX(model_path)
        print("    Inference backend: OpenCV DNN (Fallback)")
    else:
        raise FileNotFoundError(f"Model file not found: {model_path}")

    names = []
    embeddings = []

    # Support two folder structures:
    # 1. Subfolders per person: dataset_dir/<person_name>/*.jpg
    # 2. Flat images named by person: dataset_dir/<person_name>.jpg
    subdirs = [d for d in sorted(os.listdir(dataset_dir)) if os.path.isdir(os.path.join(dataset_dir, d))]

    if subdirs:
        for person_name in subdirs:
            person_dir = os.path.join(dataset_dir, person_name)
            images = glob.glob(os.path.join(person_dir, "*.jpg")) + \
                     glob.glob(os.path.join(person_dir, "*.png")) + \
                     glob.glob(os.path.join(person_dir, "*.jpeg"))
            if not images:
                continue

            person_embs = []
            for img_path in images:
                img = cv2.imread(img_path)
                tensor = preprocess_face(img)
                if tensor is None:
                    continue
                if use_ort:
                    emb = extract_embedding_ort(session, input_name, tensor)
                else:
                    emb = extract_embedding_cv(net, tensor)
                person_embs.append(emb)

            if person_embs:
                # Average multiple embeddings if multiple images exist
                avg_emb = np.mean(person_embs, axis=0)
                avg_emb = avg_emb / np.linalg.norm(avg_emb)
                names.append(person_name[:31])
                embeddings.append(avg_emb.astype(np.float32))
                print(f"  [+] Enrolled: {person_name} ({len(person_embs)} image(s))")
    else:
        # Flat files
        flat_images = glob.glob(os.path.join(dataset_dir, "*.jpg")) + \
                      glob.glob(os.path.join(dataset_dir, "*.png")) + \
                      glob.glob(os.path.join(dataset_dir, "*.jpeg"))
        for img_path in sorted(flat_images):
            person_name = os.path.splitext(os.path.basename(img_path))[0]
            img = cv2.imread(img_path)
            tensor = preprocess_face(img)
            if tensor is None:
                continue
            if use_ort:
                emb = extract_embedding_ort(session, input_name, tensor)
            else:
                emb = extract_embedding_cv(net, tensor)
            names.append(person_name[:31])
            embeddings.append(emb)
            print(f"  [+] Enrolled: {person_name} from {os.path.basename(img_path)}")

    num_faces = len(names)
    if num_faces == 0:
        print("ERROR: No faces found to enroll!")
        return False

    print(f"\n==> Writing {num_faces} faces to {output_path}...")
    with open(output_path, "wb") as f:
        # 1. Header (int32 face count)
        f.write(struct.pack("i", num_faces))
        # 2. Names block (32 bytes per name)
        for name in names:
            padded = name.encode('utf-8').ljust(32, b'\x00')
            f.write(padded)
        # 3. Embeddings block (512 float32 per face)
        for emb in embeddings:
            f.write(emb.tobytes())

    total_size = 4 + (num_faces * 32) + (num_faces * 512 * 4)
    print(f"==> Database successfully generated! Total size: {total_size:,} bytes")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enroll faces into DeepStream InsightFace database.")
    parser.add_argument("--dataset-dir", type=str, required=True,
                        help="Path to folder containing person images or subfolders.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Path to w600k ONNX model (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help=f"Output database path (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()

    build_database(args.dataset_dir, args.model, args.output)
