import cv2
import json
import glob
import os
import faiss
import pickle
import numpy as np

def generate_index_from_ds_crops():
    print("Generating index from DeepStream-style unaligned crops...")
    
    dataset_dir = "/home/bidaal/Documents/face-recognition/FaceRecognitionApp/version5/app/dataset/*"
    person_folders = glob.glob(dataset_dir)
    
    out_dir = "/home/bidaal/insightface_deepstream_pc/ds_crops"
    os.makedirs(out_dir, exist_ok=True)
    
    for folder in person_folders:
        if not os.path.isdir(folder): continue
        person_name = os.path.basename(folder)
        
        person_out_dir = os.path.join(out_dir, person_name)
        os.makedirs(person_out_dir, exist_ok=True)
        
        meta_files = glob.glob(os.path.join(folder, "meta_*.json"))
        
        for meta_file in meta_files:
            with open(meta_file, 'r') as f:
                meta = json.load(f)
                
            img_filename = meta['image_file']
            img_path = os.path.join(folder, img_filename)
            
            if not os.path.exists(img_path):
                continue
                
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Deepstream unaligned bounding box crop
            # The bbox from SCRFD is [left, top, right, bottom]
            bbox = [int(v) for v in meta['bbox']]
            l, t, r, b = bbox
            
            # constrain to image bounds
            h, w, _ = img.shape
            l = max(0, l)
            t = max(0, t)
            r = min(w, r)
            b = min(h, b)
            
            # Crop the raw face just like Deepstream PGIE does!
            face_crop = img[t:b, l:r]
            
            if face_crop.size == 0:
                continue
                
            # Resize identically to SGIE nvstreammux scaling
            face_crop = cv2.resize(face_crop, (112, 112))
            
            # Save the cropped face for DeepStream nvinfer to process!
            
            if face_crop.size == 0:
                continue
                
            # Save the cropped face for DeepStream nvinfer to process!
            out_path = os.path.join(person_out_dir, f"dscrop_{os.path.basename(img_filename)}")
            cv2.imwrite(out_path, face_crop)
            
    print(f"Extraction complete! DeepStream crops saved to {out_dir}")

if __name__ == '__main__':
    generate_index_from_ds_crops()
