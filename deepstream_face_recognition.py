#!/usr/bin/env python3
import sys
import gi
import pyds
import faiss
import pickle
import numpy as np

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import time

frame_count = 0
start_time = time.time()
fps_calc_interval = 30

def osd_sink_pad_buffer_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        print("Unable to get GstBuffer ")
        return

    # Retrieve batch metadata from the gst_buffer
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    global frame_count, start_time
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            frame_count += 1
            if frame_count % fps_calc_interval == 0:
                end_time = time.time()
                fps = fps_calc_interval / (end_time - start_time)
                print(f"\n{'='*50}\n*** PIPELINE FPS: {fps:.2f} ***\n{'='*50}\n", flush=True)
                start_time = end_time
        except StopIteration:
            break

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            l_user = obj_meta.obj_user_meta_list
            if not l_user:
                pass # print("No user meta for obj")
            while l_user is not None:
                try:
                    user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                except StopIteration:
                    break
                
                if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                    tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                    # Check if tensor corresponds to SGIE (gie-unique-id=2)
                    if tensor_meta.unique_id == 2:
                        for layer in range(tensor_meta.num_output_layers):
                            layer_info = pyds.get_nvds_LayerInfo(tensor_meta, layer)
                            if layer_info.layerName == "516":
                                ptr = pyds.get_ptr(layer_info.buffer)
                                import ctypes
                                ptr_c = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
                                embedding_array = np.ctypeslib.as_array(ptr_c, shape=(512,))
                                
                                # Reshape and normalize 
                                query_embedding = embedding_array.reshape(1, 512).astype(np.float32)
                                faiss.normalize_L2(query_embedding)

                                # Search the FAISS index
                                D, I = main_index.search(query_embedding, 1)
                                similarity = D[0][0]
                                idx = I[0][0]
                                
                                threshold = 0.40 # set a similarity threshold
                                if similarity > threshold and idx != -1:
                                    recognized_name = main_dict['names'].get(idx, "Unknown")
                                    print(f"Recognized: {recognized_name} | Score: {similarity:.4f}")
                                    
                                    # Update OSD display
                                    obj_meta.text_params.display_text = f"{recognized_name} {similarity:.2f}"
                                    obj_meta.text_params.text_bg_clr.red = 0.0
                                    obj_meta.text_params.text_bg_clr.green = 1.0
                                    obj_meta.text_params.text_bg_clr.blue = 0.0
                                else:
                                    print(f"Unknown (Best match: {main_dict['names'].get(idx, 'None')} @ {similarity:.4f})")
                                    obj_meta.text_params.display_text = "Unknown"
                                    obj_meta.text_params.text_bg_clr.red = 1.0
                                    obj_meta.text_params.text_bg_clr.green = 0.0
                                    obj_meta.text_params.text_bg_clr.blue = 0.0

                try:
                    l_user = l_user.next
                except StopIteration:
                    break

            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        try:
            l_frame = l_frame.next
        except StopIteration:
            break
            
    return Gst.PadProbeReturn.OK

def main():
    global main_index, main_dict
    
    # Load Faiss Index and Pickle Dict
    print("Loading indices...")
    index_dir = "/home/shyam/Face_Recognition/FaceRecognitionApp/version5/app/models/insightface_w600k/indices/"
    main_index = faiss.read_index(f"{index_dir}/ds_main.index")
    with open(f"{index_dir}/ds_main.pkl", "rb") as f:
        main_dict = pickle.load(f)
        
    # Standard GStreamer initialization
    Gst.init(None)

    print("Creating Pipeline elements")
    pipeline = Gst.Pipeline()
    
    # Create Source Bins
    def create_source_bin(index, uri):
        bin_name = f"source-bin-{index}"
        nbin = Gst.Bin.new(bin_name)
        
        # uri_decode_bin handles decoding and converts to raw video
        uri_decode_bin = Gst.ElementFactory.make("uridecodebin", f"uri-decode-bin-{index}")
        uri_decode_bin.set_property("uri", uri)
        
        def cb_newpad(decodebin, pad, data):
            caps = pad.get_current_caps()
            if not caps: caps = pad.query_caps(None)
            structure = caps.get_structure(0)
            name = structure.get_name()
            if name.find("video") != -1:
                next_elem_pad = data.get_static_pad("sink")
                if not next_elem_pad.is_linked():
                    pad.link(next_elem_pad)

        nbin.add(uri_decode_bin)
        
        # We need a converter inside the bin to ensure output is NVMM for streammux
        nvvidconv = Gst.ElementFactory.make("nvvideoconvert", f"nvvidconv-{index}")
        capsfilter = Gst.ElementFactory.make("capsfilter", f"capsfilter-{index}")
        capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA"))
        
        nbin.add(nvvidconv)
        nbin.add(capsfilter)
        
        uri_decode_bin.connect("pad-added", cb_newpad, nvvidconv)
        nvvidconv.link(capsfilter)
        
        # Add a ghost pad to the bin
        pad = capsfilter.get_static_pad("src")
        ghost_pad = Gst.GhostPad.new("src", pad)
        nbin.add_pad(ghost_pad)
        
        return nbin
    
    # Source 0: File
    bin0 = create_source_bin(0, "file:///home/shyam/insightface_deepstream_pc/input_test_video.mp4")
    # Source 1: Webcam (using v4l2:// uri for uridecodebin)
    bin1 = create_source_bin(1, "v4l2:///dev/video0")

    streammux = Gst.ElementFactory.make("nvstreammux", "streammux")
    if not streammux: print("Failed to create nvstreammux")
    streammux.set_property("width", 1280)
    streammux.set_property("height", 720)
    streammux.set_property("batch-size", 2)
    streammux.set_property("batched-push-timeout", 40000)
    streammux.set_property("live-source", 1)

    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    if not pgie: print("Failed to create pgie")
    pgie.set_property("config-file-path", "config_infer_scrfd_500m.txt")

    sgie = Gst.ElementFactory.make("nvinfer", "secondary-inference")
    if not sgie: print("Failed to create sgie")
    sgie.set_property("config-file-path", "config_infer_sgie_w600k.txt")

    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv")
    if not nvvidconv: print("Failed to create nvvidconv")

    nvosd = Gst.ElementFactory.make("nvdsosd", "nvosd")
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 2)
    tiler.set_property("columns", 1)
    tiler.set_property("width", 1280)
    tiler.set_property("height", 720)

    sink = Gst.ElementFactory.make("nveglglessink", "eglsink")
    sink.set_property("sync", 0)

    print("Adding elements to pipeline")
    pipeline.add(bin0); pipeline.add(bin1); pipeline.add(streammux)
    pipeline.add(pgie); pipeline.add(sgie); pipeline.add(nvvidconv); pipeline.add(tiler); pipeline.add(nvosd); pipeline.add(sink)

    # Link Bins to Streammux
    sinkpad0 = streammux.get_request_pad("sink_0")
    srcpad0 = bin0.get_static_pad("src")
    srcpad0.link(sinkpad0)

    sinkpad1 = streammux.get_request_pad("sink_1")
    srcpad1 = bin1.get_static_pad("src")
    srcpad1.link(sinkpad1)

    # Final links
    streammux.link(pgie)
    pgie.link(sgie)
    sgie.link(nvvidconv)
    nvvidconv.link(tiler)
    tiler.link(nvosd)
    nvosd.link(sink)

    print("Adding probe")
    osd_sink_pad = nvosd.get_static_pad("sink")
    if not osd_sink_pad:
        print(" Unable to get sink pad of nvosd")
    else:
        osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    
    def bus_call(bus, message, loop):
        t = message.type
        if t == Gst.MessageType.EOS:
            print("End of stream")
            loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"Error: {err}, {debug}")
            loop.quit()
        return True

    bus.connect("message", bus_call, loop)

    print("Starting pipeline...")
    pipeline.set_state(Gst.State.PLAYING)
    
    try:
        loop.run()
    except Exception as e:
        print(f"Exception: {e}")
    finally:
        print("Cleaning up pipeline")
        pipeline.set_state(Gst.State.NULL)


if __name__ == '__main__':
    main()
