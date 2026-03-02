import sys
import gi
import pyds
import faiss
import pickle
import numpy as np
import os
import glob
from gi.repository import Gst, GLib

gi.require_version('Gst', '1.0')

# Global variables to hold collected embeddings
embeddings = []
labels = []
label_to_name = {}
name_to_label = {}
current_label = 0

# Track which image we are processing (since DeepStream batches might be asynchronous, but for filesrc with 1 pipeline, it's mostly sequential if we push one by one, 
# but it's easier to just pass a list of files and rely on user-meta or just sequence if we use a new pipeline per file, or a custom source.
# For simplicity and correctness with DeepStream, we'll run a new pipeline for each image.
# Doing this for ~90 images is completely fine.

def process_image(image_path, person_name):
    global embeddings, labels, label_to_name, name_to_label, current_label

    if person_name not in name_to_label:
        name_to_label[person_name] = current_label
        label_to_name[current_label] = person_name
        current_label += 1

    label = name_to_label[person_name]

    Gst.init(None)

    pipeline = Gst.Pipeline()
    
    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property("location", image_path)
    
    # decode jpg
    jpegdec = Gst.ElementFactory.make("jpegdec", "jpeg-decoder")
    
    # videoconvert to adapt color formats
    vidconv1 = Gst.ElementFactory.make("videoconvert", "vidconv1")
    
    # nvvidconv to move to NVMM memory
    nvvidconv1 = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv1")
    
    cap_filter = Gst.ElementFactory.make("capsfilter", "capsfilter")
    caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA")
    cap_filter.set_property("caps", caps)

    streammux = Gst.ElementFactory.make("nvstreammux", "streammux")
    streammux.set_property("width", 112) # w600k takes 112x112
    streammux.set_property("height", 112)
    streammux.set_property("batch-size", 1)
    streammux.set_property("batched-push-timeout", 40000)

    # Use the w600k model as the PRIMARY GIE for this script (process-mode=1)
    # The images are already cropped faces.
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property("config-file-path", "config_infer_sgie_w600k.txt")
    # Override process-mode to 1 (primary) so we don't need a detector
    pgie.set_property("process-mode", 1)

    sink = Gst.ElementFactory.make("fakesink", "fakesink")

    pipeline.add(source)
    pipeline.add(jpegdec)
    pipeline.add(vidconv1)
    pipeline.add(nvvidconv1)
    pipeline.add(cap_filter)
    pipeline.add(streammux)
    pipeline.add(pgie)
    pipeline.add(sink)

    source.link(jpegdec)
    jpegdec.link(vidconv1)
    vidconv1.link(nvvidconv1)
    nvvidconv1.link(cap_filter)
    
    # link to streammux
    sinkpad = streammux.get_request_pad("sink_0")
    srcpad = cap_filter.get_static_pad("src")
    srcpad.link(sinkpad)

    streammux.link(pgie)
    pgie.link(sink)

    found_embedding = False

    def pgie_src_pad_buffer_probe(pad, info, u_data):
        nonlocal found_embedding
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            except StopIteration:
                break

            # Since process-mode is 1, tensor output is attached to frame_meta in frame_user_meta_list
            l_user = frame_meta.frame_user_meta_list
            while l_user is not None:
                try:
                    user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                except StopIteration:
                    break
                
                if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                    tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                    # pgie has unique_id=2 from the config file, but let's check tensor_meta
                    for layer in range(tensor_meta.num_output_layers):
                        layer_info = pyds.get_nvds_LayerInfo(tensor_meta, layer)
                        if layer_info.layerName == "516":
                            ptr = pyds.get_ptr(layer_info.buffer)
                            import ctypes
                            ptr_c = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
                            embedding_array = np.ctypeslib.as_array(ptr_c, shape=(512,))
                            
                            query_embedding = embedding_array.reshape(1, 512).astype(np.float32)
                            faiss.normalize_L2(query_embedding)
                            
                            embeddings.append(query_embedding[0])
                            labels.append(label)
                            found_embedding = True

                try:
                    l_user = l_user.next
                except StopIteration:
                    break

            try:
                l_frame = l_frame.next
            except StopIteration:
                break
                
        return Gst.PadProbeReturn.OK

    pgie_src_pad = pgie.get_static_pad("src")
    pgie_src_pad.add_probe(Gst.PadProbeType.BUFFER, pgie_src_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    
    def bus_call(bus, message, loop):
        t = message.type
        if t == Gst.MessageType.EOS:
            loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"Error processing {image_path}: {err}")
            loop.quit()
        return True

    bus.connect("message", bus_call, loop)

    pipeline.set_state(Gst.State.PLAYING)
    loop.run()
    pipeline.set_state(Gst.State.NULL)
    
    return found_embedding


def main():
    dataset_dir = "/home/bidaal/insightface_deepstream_pc/ds_crops/*"
    person_folders = glob.glob(dataset_dir)
    
    total_processed = 0
    total_found = 0

    for folder in person_folders:
        if not os.path.isdir(folder): continue
        person_name = os.path.basename(folder)
        image_files = glob.glob(os.path.join(folder, "dscrop*.jpg")) + glob.glob(os.path.join(folder, "dscrop*.png"))
        
        for img_path in image_files:
            #print(f"Processing {person_name}: {os.path.basename(img_path)}")
            success = process_image(img_path, person_name)
            total_processed += 1
            if success:
                total_found += 1
            else:
                print(f"Warning: No embedding found for {img_path}")

    print(f"\nCompleted! Processed {total_processed} images, extracted {total_found} embeddings.")

    if total_found > 0:
        # Build FAISS index
        print("Building FAISS index...")
        index = faiss.IndexFlatIP(512)
        emb_matrix = np.array(embeddings).astype(np.float32)
        index.add(emb_matrix)
        
        out_dir = "/home/shyam/Face_Recognition/FaceRecognitionApp/version5/app/models/insightface_w600k/indices"
        faiss.write_index(index, os.path.join(out_dir, "ds_main.index"))
        
        # Save mapping
        mapping = {
            'names': {i: label_to_name[labels[i]] for i in range(len(labels))},
            'next_id': len(labels)
        }
        with open(os.path.join(out_dir, "ds_main.pkl"), "wb") as f:
            pickle.dump(mapping, f)
            
        print(f"Saved ds_main.index and ds_main.pkl to {out_dir}")
        print(f"Total unique people: {len(label_to_name)}")


if __name__ == '__main__':
    main()
