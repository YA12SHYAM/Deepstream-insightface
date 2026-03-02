# import os
# import glob
# import struct
# import cv2
# import numpy as np
# import onnxruntime as ort

# # Configuration
# DATASET_DIR = os.path.expanduser("~/Documents/face-recognition/FaceRecognitionApp/version5/app/dataset")
# ONNX_MODEL_PATH = "w600k_mbf_dynamic.onnx"
# OUTPUT_BIN_FILE = "known_faces.bin"

# def preprocess_image(img_path):
#     """
#     Replicates DeepStream's exact preprocessing:
#     net-scale-factor=0.0078125, offsets=127.5;127.5;127.5, model-color-format=0 (RGB)
#     """
#     img = cv2.imread(img_path)
#     if img is None:
#         print(f"Failed to read {img_path}")
#         return None
        
#     # 1. BGR to RGB
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
#     # 2. Resize to 112x112 (InsightFace standard)
#     img = cv2.resize(img, (112, 112))
    
#     # 3. Float32 conversion and DeepStream math: (pixel - 127.5) * 0.0078125
#     img = img.astype(np.float32)
#     img = (img - 127.5) * 0.0078125
    
#     # 4. HWC to CHW format
#     img = np.transpose(img, (2, 0, 1))
    
#     # 5. Add batch dimension: shape becomes (1, 3, 112, 112)
#     img = np.expand_dims(img, axis=0)
    
#     return img

# def main():
#     print(f"Loading ONNX model: {ONNX_MODEL_PATH}...")
#     session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['TensorRTExecutionProvider','CUDAExecutionProvider', 'CPUExecutionProvider'])
#     input_name = session.get_inputs()[0].name

#     identities = []
#     database_embeddings = []

#     # Iterate through the person folders
#     for person_name in sorted(os.listdir(DATASET_DIR)):
#         person_dir = os.path.join(DATASET_DIR, person_name)
#         if not os.path.isdir(person_dir):
#             continue

#         # Find all aligned images for this person
#         search_pattern = os.path.join(person_dir, "aligned_*.jpg")
#         image_paths = glob.glob(search_pattern)
        
#         if not image_paths:
#             print(f"Skipping {person_name}: No 'aligned_*.jpg' images found.")
#             continue

#         print(f"Processing {person_name} ({len(image_paths)} aligned images)...")
        
#         person_embeddings = []
#         for img_path in image_paths:
#             img_tensor = preprocess_image(img_path)
#             if img_tensor is not None:
#                 # Run inference
#                 emb = session.run(None, {input_name: img_tensor})[0][0]
#                 person_embeddings.append(emb)

#         if person_embeddings:
#             # Calculate the centroid (average) embedding for this person to increase robustness
#             avg_emb = np.mean(person_embeddings, axis=0)
            
#             # L2 Normalize the averaged embedding
#             avg_emb = avg_emb / np.linalg.norm(avg_emb)
            
#             identities.append(person_name)
#             database_embeddings.append(avg_emb)

#     num_faces = len(identities)
#     print(f"\nSuccessfully extracted {num_faces} identities. Writing to {OUTPUT_BIN_FILE}...")

#     # Write the C++ binary file
#     with open(OUTPUT_BIN_FILE, "wb") as f:
#         # 1. Write the integer count
#         f.write(struct.pack('i', num_faces))
        
#         # 2. Write the padded names (32 bytes each)
#         for name in identities:
#             name_bytes = name.encode('utf-8').ljust(32, b'\x00')
#             f.write(name_bytes)
            
#         # 3. Write the flat float array of all embeddings
#         flat_embeddings = np.array(database_embeddings, dtype=np.float32).flatten()
#         f.write(flat_embeddings.tobytes())

#     print("Done! You can now run your DeepStream C++ pipeline.")

# if __name__ == "__main__":
#     main()


# import os
# import glob
# import struct
# import cv2
# import numpy as np
# import onnxruntime as ort

# # Configuration
# DATASET_DIR = os.path.expanduser("~/Documents/face-recognition/FaceRecognitionApp/version5/app/dataset")
# ONNX_MODEL_PATH = "w600k_mbf_dynamic.onnx"
# OUTPUT_BIN_FILE = "known_faces.bin"

# def preprocess_image(img_path):
#     img = cv2.imread(img_path)
#     if img is None: return None
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img = cv2.resize(img, (112, 112))
#     img = (img.astype(np.float32) - 127.5) * 0.0078125
#     img = np.transpose(img, (2, 0, 1))
#     return np.expand_dims(img, axis=0)

# def main():
#     session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CUDAExecutionProvider'])
#     input_name = session.get_inputs()[0].name
    
#     entries = []

#     for person_name in sorted(os.listdir(DATASET_DIR)):
#         person_dir = os.path.join(DATASET_DIR, person_name)
#         if not os.path.isdir(person_dir): continue

#         image_paths = glob.glob(os.path.join(person_dir, "frame_*.jpg"))
#         for img_path in image_paths:
#             img_tensor = preprocess_image(img_path)
#             if img_tensor is not None:
#                 emb = session.run(None, {input_name: img_tensor})[0][0]
#                 # L2 Normalize for Cosine Similarity
#                 emb = emb / np.linalg.norm(emb)
#                 entries.append((person_name, emb))

#     with open(OUTPUT_BIN_FILE, "wb") as f:
#         f.write(struct.pack('i', len(entries)))
#         for name, emb in entries:
#             # Encode and pad to exactly 32 bytes with null terminators
#             name_bytes = name.encode('utf-8')[:31] # Truncate if too long
#             padded_name = name_bytes.ljust(32, b'\x00') 
#             f.write(padded_name)
#             # Ensure embedding is float32
#             f.write(emb.astype(np.float32).tobytes())
#     print(f"Index built with {len(entries)} independent vectors.")

# if __name__ == "__main__":
#     main()



import os
import glob
import struct
import cv2
import numpy as np
import onnxruntime as ort

# Configuration
DATASET_DIR = os.path.expanduser("~/Documents/face-recognition/FaceRecognitionApp/version5/app/dataset")
DETECTOR_MODEL_PATH = "det_500m_dynamic.onnx"
RECOGNIZER_MODEL_PATH = "w600k_mbf_dynamic.onnx"
OUTPUT_BIN_FILE = "known_faces.bin"

# Network input size for SCRFD
NET_W, NET_H = 640, 640

# Replicating the HeadInfo struct from your C++ parser
HEADS = [
    {'stride': 8,  'score_name': '443_batched', 'bbox_name': '446_batched'},
    {'stride': 16, 'score_name': '468_batched', 'bbox_name': '471_batched'},
    {'stride': 32, 'score_name': '493_batched', 'bbox_name': '496_batched'}
]

def parse_scrfd_outputs(session_outputs, output_names, conf_thresh=0.5):
    """Replicates NvDsInferParseCustomSCRFD from C++ in Python"""
    boxes = []
    scores = []
    
    # Map outputs by name for easy access
    outputs_dict = {name: tensor for name, tensor in zip(output_names, session_outputs)}
    
    for head in HEADS:
        stride = head['stride']
        score_tensor = outputs_dict[head['score_name']][0] # Shape: [num_anchors, 1]
        bbox_tensor = outputs_dict[head['bbox_name']][0]   # Shape: [num_anchors, 4]
        
        # Flatten scores to 1D
        score_flat = score_tensor.flatten()
        
        # Find indices that pass the threshold
        valid_indices = np.where(score_flat > conf_thresh)[0]
        if len(valid_indices) == 0: continue
            
        grid_w = NET_W // stride
        
        for idx in valid_indices:
            score = score_flat[idx]
            anchor_idx = idx // 2
            
            # Replicating C++ cx, cy math
            cx = (anchor_idx % grid_w + 0.5) * stride
            cy = (anchor_idx // grid_w + 0.5) * stride
            
            # Replicating C++ bbox math
            bbox = bbox_tensor[idx]
            x1 = cx - bbox[0] * stride
            y1 = cy - bbox[1] * stride
            x2 = cx + bbox[2] * stride
            y2 = cy + bbox[3] * stride
            
            # Convert to [left, top, width, height] for OpenCV NMS
            boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
            scores.append(float(score))
            
    return boxes, scores

def main():
    print("Loading SCRFD Detector (Raw ONNX)...")
    det_session = ort.InferenceSession(DETECTOR_MODEL_PATH, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    det_input_name = det_session.get_inputs()[0].name
    det_output_names = [out.name for out in det_session.get_outputs()]

    print("Loading ArcFace Recognizer...")
    rec_session = ort.InferenceSession(RECOGNIZER_MODEL_PATH, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    rec_input_name = rec_session.get_inputs()[0].name
    
    entries = []

    for person_name in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir): continue

        image_paths = glob.glob(os.path.join(person_dir, "frame_*.jpg")) + glob.glob(os.path.join(person_dir, "frame_*.png"))
        if not image_paths: continue
            
        print(f"Processing {person_name} ({len(image_paths)} frames)...")
        person_embeddings = []
        
        for img_path in image_paths:
            orig_img = cv2.imread(img_path)
            if orig_img is None: continue
            
            orig_h, orig_w = orig_img.shape[:2]
            
            # 1. SCRFD Preprocessing (Resize to 640x640, Normalize)
            det_img = cv2.resize(orig_img, (NET_W, NET_H))
            det_img = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
            det_img = (det_img.astype(np.float32) - 127.5) * 0.0078125
            det_img = np.transpose(det_img, (2, 0, 1))
            det_tensor = np.expand_dims(det_img, axis=0)
            
            # 2. Run SCRFD Inference
            det_outputs = det_session.run(det_output_names, {det_input_name: det_tensor})
            
            # 3. Parse and NMS
            boxes, scores = parse_scrfd_outputs(det_outputs, det_output_names, conf_thresh=0.5)
            if not boxes: continue
                
            indices = cv2.dnn.NMSBoxes(boxes, scores, 0.5, 0.4)
            if len(indices) == 0: continue
            
            # Grab the best face
            best_idx = indices[0]
            x, y, w, h = boxes[best_idx]
            
            # Scale the bounding box back to the original image resolution
            scale_x = orig_w / NET_W
            scale_y = orig_h / NET_H
            x, y, w, h = x * scale_x, y * scale_y, w * scale_x, h * scale_y
            
            # 4. EXACT DeepStream C++ Math for Expansion
            center_x = x + w / 2.0
            center_y = y + h / 2.0
            max_dim = max(w, h)
            new_size = max_dim * 1.20 # 20% Expansion
            center_y += h * 0.08      # 8% Shift Down
            
            new_left = int(max(0, center_x - new_size / 2.0))
            new_top = int(max(0, center_y - new_size / 2.0))
            new_right = int(min(orig_w, new_left + new_size))
            new_bottom = int(min(orig_h, new_top + new_size))
            
            # Crop from the high-res original image
            crop = orig_img[new_top:new_bottom, new_left:new_right]
            if crop.size == 0: continue
            
            # 5. ArcFace Preprocessing
            crop = cv2.resize(crop, (112, 112))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = (crop.astype(np.float32) - 127.5) * 0.0078125
            crop = np.transpose(crop, (2, 0, 1))
            crop_tensor = np.expand_dims(crop, axis=0)
            
            # 6. Extract Embedding
            emb = rec_session.run(None, {rec_input_name: crop_tensor})[0][0]
            emb = emb / np.linalg.norm(emb)
            person_embeddings.append(emb)

        if person_embeddings:
            avg_emb = np.mean(person_embeddings, axis=0)
            avg_emb = avg_emb / np.linalg.norm(avg_emb)
            entries.append((person_name, avg_emb))

    print(f"\nWriting {len(entries)} identities to {OUTPUT_BIN_FILE}...")
    with open(OUTPUT_BIN_FILE, "wb") as f:
        f.write(struct.pack('i', len(entries)))
        for name, emb in entries:
            name_bytes = name.encode('utf-8')[:31]
            padded_name = name_bytes.ljust(32, b'\x00') 
            f.write(padded_name)
            f.write(emb.astype(np.float32).tobytes())
            
    print("Done! Database mathematically synced with DeepStream pipeline.")

if __name__ == "__main__":
    main()