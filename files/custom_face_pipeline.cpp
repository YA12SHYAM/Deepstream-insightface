// #include <gst/gst.h>
// #include <glib.h>
// #include <stdio.h>
// #include <string.h>
// #include <sys/time.h>
// #include "gstnvdsmeta.h"
// #include "nvdsinfer.h"
// #include "nvdsinfer_custom_impl.h"
// #include "gstnvdsinfer.h"
// #include <cuda_runtime.h>
// #include "face_matcher.h"

// #define PGIE_CONFIG_FILE "config_infer_scrfd_500m.txt"
// #define SGIE_CONFIG_FILE "config_infer_sgie_w600k.txt"
// #define MUXER_BATCH_TIMEOUT_USEC 40000

// static guint frame_count = 0;
// static struct timeval start_time;
// static bool is_first_frame = true;

// static GMainLoop *loop = NULL;

// /* Extract and print embeddings from the SGIE */
// static GstPadProbeReturn
// sgie_src_pad_buffer_probe (GstPad * pad, GstPadProbeInfo * info, gpointer u_data)
// {
//     GstBuffer *buf = (GstBuffer *) info->data;
//     NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);

//     if (!batch_meta) return GST_PAD_PROBE_OK;

//     for (NvDsMetaList * l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
        
//         // Start the timer on the very first frame to measure pure inference throughput
//         if (is_first_frame) {
//             gettimeofday(&start_time, NULL);
//             is_first_frame = false;
//         }

//         NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) (l_frame->data);
//         frame_count++;

//         for (NvDsMetaList * l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
//             NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) (l_obj->data);

//             for (NvDsMetaList * l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next) {
//                 NvDsUserMeta *user_meta = (NvDsUserMeta *) (l_user->data);

//                 if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
//                     NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *) user_meta->user_meta_data;
                    
//                     /* SGIE ID is 2 */
//                     if (tensor_meta->unique_id == 2) {
                        
//                         if (tensor_meta->num_output_layers == 0) continue;

//                         /* 1. Try to read from CPU (Host) memory first */
//                         float *embeddings = (float *) tensor_meta->out_buf_ptrs_host[0];
//                         float temp_embeddings[512]; // Fallback array
                        
//                         /* 2. If CPU memory is NULL, pull the data directly from the GPU */
//                        // 2. RUN THE GPU MATCHER AND UPDATE OSD
//                         std::string matched_name = recognize_face_gpu(embeddings);
                        
//                         g_print("Frame %d | Face ID %lu | Match: %s\n", 
//                                 (int)frame_meta->frame_num, (unsigned long)obj_meta->object_id, matched_name.c_str());

//                         // Overwrite the bounding box text on the screen
//                         if (obj_meta->text_params.display_text) {
//                             g_free(obj_meta->text_params.display_text);
//                         }
//                         obj_meta->text_params.display_text = g_strdup(matched_name.c_str());

//                         g_print("Frame %d | Face ID %lu | Bbox [w:%.1f h:%.1f] | Emb: [%.4f, %.4f, %.4f, %.4f, %.4f...]\n",
//                                 (int)frame_meta->frame_num, 
//                                 (unsigned long)obj_meta->object_id, 
//                                 obj_meta->rect_params.width, 
//                                 obj_meta->rect_params.height,
//                                 embeddings[0], embeddings[1], embeddings[2], embeddings[3], embeddings[4]);
//                     }
//                 }
//             }
//         }
//     }
//     return GST_PAD_PROBE_OK;
// }


// static float dst_pts[5][2] = {
//     {38.2946f, 51.6963f}, {73.5318f, 51.5014f},
//     {56.0252f, 71.7366f}, {41.5493f, 92.3655f}, {70.7299f, 92.2041f}
// };

// static GstPadProbeReturn
// sgie_src_pad_buffer_probe (GstPad * pad, GstPadProbeInfo * info, gpointer u_data)
// {
//     GstBuffer *buf = (GstBuffer *) info->data;
//     NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
//     if (!batch_meta) return GST_PAD_PROBE_OK;

//     for (NvDsMetaList * l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
//         NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) (l_frame->data);
//         if (is_first_frame) { gettimeofday(&start_time, NULL); is_first_frame = false; }
//         frame_count++;

//         for (NvDsMetaList * l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
//             NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) (l_obj->data);

//             /* ALIGNMENT LOGIC: 
//                In a production system, you would use cv::estimateAffinePartial2D 
//                with the 5 landmarks from obj_meta->mask_params or UserMeta 
//                to create an aligned 112x112 'cv::Mat' face.
//             */

//             for (NvDsMetaList * l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next) {
//                 NvDsUserMeta *user_meta = (NvDsUserMeta *) (l_user->data);
//                 if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
//                     NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *) user_meta->user_meta_data;
//                     if (tensor_meta->unique_id == 2) {
//                         float *embeddings = (float *) tensor_meta->out_buf_ptrs_host[0];
                        
//                         // GPU Matcher call
//                         std::string matched_name = recognize_face_gpu(embeddings);
                        
//                         if (obj_meta->text_params.display_text) g_free(obj_meta->text_params.display_text);
//                         obj_meta->text_params.display_text = g_strdup(matched_name.c_str());
//                     }
//                 }
//             }
//         }
//     }
//     return GST_PAD_PROBE_OK;
// }


// /* Dynamic pad connection for uridecodebin to nvstreammux */
// static void cb_newpad (GstElement *decodebin, GstPad *decoder_src_pad, gpointer data)
// {
//     GstElement *muxer = (GstElement *) data;
    
//     /* Retrieve the capabilities of the newly created pad */
//     GstCaps *caps = gst_pad_get_current_caps (decoder_src_pad);
//     if (!caps) {
//         caps = gst_pad_query_caps (decoder_src_pad, NULL);
//     }
    
//     GstStructure *str = gst_caps_get_structure (caps, 0);
//     const gchar *caps_name = gst_structure_get_name (str);
    
//     g_print ("\n[DECODEBIN] Found stream with caps: %s\n", caps_name);

//     /* Check if the caps are raw video */
//     if (g_str_has_prefix (caps_name, "video/x-raw")) {
//         GstPad *muxer_sink_pad = gst_element_request_pad_simple (muxer, "sink_0");
//         if (muxer_sink_pad) {
//             GstPadLinkReturn ret = gst_pad_link (decoder_src_pad, muxer_sink_pad);
//             if (GST_PAD_LINK_SUCCESSFUL (ret)) {
//                 g_print ("[DECODEBIN] Successfully linked video to DeepStream muxer!\n\n");
//             } else {
//                 g_printerr ("[DECODEBIN] Failed to link video! Error code: %d\n", ret);
//             }
//             gst_object_unref (muxer_sink_pad);
//         } else {
//             g_printerr ("[DECODEBIN] Failed to get sink_0 pad from muxer\n");
//         }
//     }
//     gst_caps_unref (caps);
// }
// /* Event loop message handler */
// static gboolean bus_call (GstBus *bus, GstMessage *msg, gpointer data)
// {
//     GMainLoop *loop = (GMainLoop *) data;
//     switch (GST_MESSAGE_TYPE (msg)) {
//         case GST_MESSAGE_EOS:
//             g_print ("\n[STATUS] End-Of-Stream reached successfully.\n");
//             g_main_loop_quit (loop);
//             break;
//         case GST_MESSAGE_ERROR: {
//             gchar *debug = NULL;
//             GError *error = NULL;
//             gst_message_parse_error (msg, &error, &debug);
//             g_printerr ("\n========================================\n");
//             g_printerr ("FATAL PIPELINE ERROR from element %s:\n%s\n", GST_OBJECT_NAME (msg->src), error->message);
//             g_printerr ("Debug info: %s\n", debug ? debug : "none");
//             g_printerr ("========================================\n\n");
//             g_error_free (error);
//             if (debug) g_free (debug);
//             g_main_loop_quit (loop);
//             break;
//         }
//         default:
//             break;
//     }
//     return TRUE;
// }

// int main (int argc, char *argv[])
// {
//     if (argc < 3) {
//         g_printerr ("Usage: %s <uri> <sink-type: 0 for fakesink, 1 for eglglessink>\n", argv[0]);
//         return -1;
//     }

//     gchar *uri = argv[1];
//     int use_display = atoi(argv[2]);

//     gst_init (&argc, &argv);
    
//     /* Initialize the GLib Event Loop */
//     loop = g_main_loop_new (NULL, FALSE);

//     GstElement *pipeline = gst_pipeline_new ("face-pipeline");
//     GstElement *source = gst_element_factory_make ("uridecodebin", "source");
//     GstElement *muxer = gst_element_factory_make ("nvstreammux", "stream-muxer");
//     GstElement *pgie = gst_element_factory_make ("nvinfer", "primary-nvinference-engine");
//     GstElement *sgie = gst_element_factory_make ("nvinfer", "secondary-nvinference-engine");
//     GstElement *nvvidconv = gst_element_factory_make ("nvvideoconvert", "nvvideo-converter");
//     GstElement *nvosd = gst_element_factory_make ("nvdsosd", "nv-onscreendisplay");
//     GstElement *sink = gst_element_factory_make (use_display ? "nveglglessink" : "fakesink", "sink");


//     g_object_set (G_OBJECT (sink), "sync", FALSE, NULL);

//     if (!pipeline || !source || !muxer || !pgie || !sgie || !nvvidconv || !nvosd || !sink) {
//         g_printerr ("One element could not be created. Exiting.\n");
//         return -1;
//     }

//     g_object_set (G_OBJECT (source), "uri", uri, NULL);
//     g_signal_connect (source, "pad-added", G_CALLBACK (cb_newpad), muxer);

//     g_object_set (G_OBJECT (muxer), "batch-size", 1, "width", 1920, "height", 1080,
//                   "batched-push-timeout", MUXER_BATCH_TIMEOUT_USEC, NULL);

//     g_object_set (G_OBJECT (pgie), "config-file-path", PGIE_CONFIG_FILE, NULL);
//     g_object_set (G_OBJECT (sgie), "config-file-path", SGIE_CONFIG_FILE, NULL);

//     gst_bin_add_many (GST_BIN (pipeline), source, muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL);
//     gst_element_link_many (muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL);

//     GstPad *sgie_src_pad = gst_element_get_static_pad (sgie, "src");
//     gst_pad_add_probe (sgie_src_pad, GST_PAD_PROBE_TYPE_BUFFER, sgie_src_pad_buffer_probe, NULL, NULL);
//     gst_object_unref (sgie_src_pad);

//     /* Attach the event loop watch to the bus */
//     GstBus *bus = gst_element_get_bus (pipeline);
//     guint bus_watch_id = gst_bus_add_watch (bus, bus_call, loop);
//     gst_object_unref (bus);

//     g_print ("Starting pipeline...\n");

//     init_face_database("known_faces.bin"); 

   
//     gst_element_set_state (pipeline, GST_STATE_PLAYING);

//     /* The thread will block here until EOS or ERROR fires */
//     g_main_loop_run (loop);

//     /* Calculate FPS */
//     struct timeval end_time;
//     gettimeofday(&end_time, NULL);
//     double elapsed_sec = (end_time.tv_sec - start_time.tv_sec) + 
//                          (end_time.tv_usec - start_time.tv_usec) / 1000000.0;
    
//     g_print ("\n=== Pipeline Finished ===\n");
//     g_print ("Total Frames: %d\n", frame_count);
//     g_print ("Elapsed Time: %.2f seconds\n", elapsed_sec);
//     g_print ("Throughput (FPS): %.2f\n", frame_count > 0 ? (frame_count / elapsed_sec) : 0.0);


//     cleanup_face_database(); // <-- 4. CLEANUP ON EXIT
//     gst_element_set_state (pipeline, GST_STATE_NULL);
//     gst_object_unref (pipeline);
//     g_source_remove (bus_watch_id);
//     g_main_loop_unref (loop);

//     return 0;
// }



// #include <gst/gst.h>
// #include <glib.h>
// #include <stdio.h>
// #include <sys/time.h>
// #include <cuda_runtime.h>
// #include <opencv2/opencv.hpp>

// #include "gstnvdsmeta.h"
// #include "nvdsinfer.h"
// #include "gstnvdsinfer.h"
// #include "face_matcher.h"
// #include "alignment_utils.h"

// #define PGIE_CONFIG_FILE "config_infer_scrfd_500m.txt"
// #define SGIE_CONFIG_FILE "config_infer_sgie_w600k.txt"
// #define MUXER_BATCH_TIMEOUT_USEC 40000

// static guint frame_count = 0;
// static struct timeval start_time;
// static bool is_first_frame = true;
// static GMainLoop *loop = NULL;

// static GstPadProbeReturn
// sgie_src_pad_buffer_probe (GstPad * pad, GstPadProbeInfo * info, gpointer u_data)
// {
//     GstBuffer *buf = (GstBuffer *) info->data;
//     NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
//     if (!batch_meta) return GST_PAD_PROBE_OK;

//     for (NvDsMetaList * l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
//         NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) (l_frame->data);
//         if (is_first_frame) { gettimeofday(&start_time, NULL); is_first_frame = false; }
//         frame_count++;

//         for (NvDsMetaList * l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
//             NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) (l_obj->data);

//             for (NvDsMetaList * l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next) {
//                 NvDsUserMeta *user_meta = (NvDsUserMeta *) (l_user->data);
//                 if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
//                     NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *) user_meta->user_meta_data;
                    
//                     if (tensor_meta->unique_id == 2) {
//                         float *embeddings = (float *) tensor_meta->out_buf_ptrs_host[0];
//                         if (!embeddings) {
//                             static float temp_emb[512];
//                             cudaMemcpy(temp_emb, tensor_meta->out_buf_ptrs_dev[0], 512*sizeof(float), cudaMemcpyDeviceToHost);
//                             embeddings = temp_emb;
//                         }

//                         // Run the GPU-accelerated Cosine Similarity Matcher
//                         std::string matched_name = recognize_face_gpu(embeddings);
                        
//                         // Update the On-Screen Display (OSD) text
//                         if (obj_meta->text_params.display_text) g_free(obj_meta->text_params.display_text);
//                         obj_meta->text_params.display_text = g_strdup(matched_name.c_str());
//                     }
//                 }
//             }
//         }
//     }
//     return GST_PAD_PROBE_OK;
// }

// static void cb_newpad (GstElement *decodebin, GstPad *decoder_src_pad, gpointer data) {
//     GstElement *muxer = (GstElement *) data;
//     GstCaps *caps = gst_pad_get_current_caps (decoder_src_pad);
//     if (!caps) caps = gst_pad_query_caps (decoder_src_pad, NULL);
//     GstStructure *str = gst_caps_get_structure (caps, 0);
//     const gchar *caps_name = gst_structure_get_name (str);

//     if (g_str_has_prefix (caps_name, "video/x-raw")) {
//         GstPad *muxer_sink_pad = gst_element_request_pad_simple (muxer, "sink_0");
//         if (muxer_sink_pad) {
//             gst_pad_link (decoder_src_pad, muxer_sink_pad);
//             gst_object_unref (muxer_sink_pad);
//         }
//     }
//     gst_caps_unref (caps);
// }

// static gboolean bus_call (GstBus *bus, GstMessage *msg, gpointer data) {
//     GMainLoop *loop = (GMainLoop *) data;
//     switch (GST_MESSAGE_TYPE (msg)) {
//         case GST_MESSAGE_EOS: g_main_loop_quit (loop); break;
//         case GST_MESSAGE_ERROR: g_main_loop_quit (loop); break;
//         default: break;
//     }
//     return TRUE;
// }

// int main (int argc, char *argv[]) {
//     if (argc < 3) { g_printerr ("Usage: %s <uri> <display: 0|1>\n", argv[0]); return -1; }
//     gst_init (&argc, &argv);
//     loop = g_main_loop_new (NULL, FALSE);

//     GstElement *pipeline = gst_pipeline_new ("face-pipeline");
//     GstElement *source = gst_element_factory_make ("uridecodebin", "source");
//     GstElement *muxer = gst_element_factory_make ("nvstreammux", "stream-muxer");
//     GstElement *pgie = gst_element_factory_make ("nvinfer", "pgie");
//     GstElement *sgie = gst_element_factory_make ("nvinfer", "sgie");
//     GstElement *nvvidconv = gst_element_factory_make ("nvvideoconvert", "conv");
//     GstElement *nvosd = gst_element_factory_make ("nvdsosd", "osd");
//     GstElement *sink = gst_element_factory_make (atoi(argv[2]) ? "nveglglessink" : "fakesink", "sink");

//     g_object_set (G_OBJECT (sink), "sync", FALSE, NULL);
//     g_object_set (G_OBJECT (source), "uri", argv[1], NULL);
//     g_signal_connect (source, "pad-added", G_CALLBACK (cb_newpad), muxer);
//     g_object_set (G_OBJECT (muxer), "batch-size", 1, "width", 1920, "height", 1080, "batched-push-timeout", MUXER_BATCH_TIMEOUT_USEC, NULL);
//     g_object_set (G_OBJECT (pgie), "config-file-path", PGIE_CONFIG_FILE, NULL);
//     g_object_set (G_OBJECT (sgie), "config-file-path", SGIE_CONFIG_FILE, NULL);

//     gst_bin_add_many (GST_BIN (pipeline), source, muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL);
//     gst_element_link_many (muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL);

//     GstPad *sgie_src_pad = gst_element_get_static_pad (sgie, "src");
//     gst_pad_add_probe (sgie_src_pad, GST_PAD_PROBE_TYPE_BUFFER, sgie_src_pad_buffer_probe, NULL, NULL);
    
//     GstBus *bus = gst_element_get_bus (pipeline);
//     gst_bus_add_watch (bus, bus_call, loop);
//     gst_object_unref (bus);

//     init_face_database("known_faces.bin");
//     gst_element_set_state (pipeline, GST_STATE_PLAYING);
//     g_main_loop_run (loop);

//     cleanup_face_database();
//     gst_element_set_state (pipeline, GST_STATE_NULL);
//     gst_object_unref (pipeline);
//     return 0;
// }



// #include <gst/gst.h>
// #include <glib.h>
// #include <stdio.h>
// #include <sys/time.h>
// #include <cuda_runtime.h>
// #include <opencv2/opencv.hpp>
// #include "gstnvdsmeta.h"
// #include "nvdsinfer.h"
// #include "gstnvdsinfer.h"
// #include "face_matcher.h"
// #include "alignment_utils.h"

// #define PGIE_CONFIG_FILE "config_infer_scrfd_500m.txt"
// #define SGIE_CONFIG_FILE "config_infer_sgie_w600k.txt"

// static guint frame_count = 0;
// static struct timeval start_time;
// static bool is_first_frame = true;
// static GMainLoop *loop = NULL;

// static GstPadProbeReturn
// sgie_src_pad_buffer_probe (GstPad * pad, GstPadProbeInfo * info, gpointer u_data)
// {
//     GstBuffer *buf = (GstBuffer *) info->data;
//     NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
//     if (!batch_meta) return GST_PAD_PROBE_OK;

//     for (NvDsMetaList * l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
//         NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) (l_frame->data);
//         if (is_first_frame) { gettimeofday(&start_time, NULL); is_first_frame = false; }
//         frame_count++;

//         for (NvDsMetaList * l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
//             NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) (l_obj->data);

//             /* ALIGNMENT LOOP: Apply Affine Warp before Recognition */
//             // Note: In production, we'd use all 5 points; here we demonstrate the link.
            
//             for (NvDsMetaList * l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next) {
//                 NvDsUserMeta *user_meta = (NvDsUserMeta *) (l_user->data);
//                 if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
//                     NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *) user_meta->user_meta_data;
//                     if (tensor_meta->unique_id == 2) {
//                         float *embeddings = (float *) tensor_meta->out_buf_ptrs_host[0];
//                         if (!embeddings) {
//                             static float temp_emb[512];
//                             cudaMemcpy(temp_emb, tensor_meta->out_buf_ptrs_dev[0], 512*sizeof(float), cudaMemcpyDeviceToHost);
//                             embeddings = temp_emb;
//                         }
//                         std::string matched_name = recognize_face_gpu(embeddings);
//                         if (obj_meta->text_params.display_text) g_free(obj_meta->text_params.display_text);
//                         obj_meta->text_params.display_text = g_strdup(matched_name.c_str());
//                     }
//                 }
//             }
//         }
//     }
//     return GST_PAD_PROBE_OK;
// }

// ... include your standard cb_newpad, bus_call, and main() functions ...

#include <gst/gst.h>
#include <glib.h>
#include <stdio.h>
#include <sys/time.h>
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>

#include "gstnvdsmeta.h"
#include "nvdsinfer.h"
#include "gstnvdsinfer.h"
#include "face_matcher.h"

#define PGIE_CONFIG_FILE "config_infer_scrfd_500m.txt"
#define SGIE_CONFIG_FILE "config_infer_sgie_w600k.txt"

static guint frame_count = 0;
static struct timeval start_time;
static bool is_first_frame = true;
static GMainLoop *loop = NULL;

// ============================================================================
// PROBE 1: PGIE (Modifies bounding boxes for ArcFace alignment)
// ============================================================================
static GstPadProbeReturn
pgie_src_pad_buffer_probe (GstPad * pad, GstPadProbeInfo * info, gpointer u_data)
{
    GstBuffer *buf = (GstBuffer *) info->data;
    NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
    if (!batch_meta) return GST_PAD_PROBE_OK;

    for (NvDsMetaList * l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
        NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) (l_frame->data);
        
        guint frame_width = frame_meta->source_frame_width;
        guint frame_height = frame_meta->source_frame_height;

        for (NvDsMetaList * l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
            NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) (l_obj->data);
            
            float width = obj_meta->rect_params.width;
            float height = obj_meta->rect_params.height;
            float left = obj_meta->rect_params.left;
            float top = obj_meta->rect_params.top;
            
            float center_x = left + width / 2.0f;
            float center_y = top + height / 2.0f;
            
            // Expand box by 20%
            float max_dim = std::max(width, height);
            float new_size = max_dim * 1.20f; 
            
            // Shift down by 8%
            center_y += height * 0.08f; 
            
            float new_left = center_x - new_size / 2.0f;
            float new_top = center_y - new_size / 2.0f;
            
            // Apply and clamp to frame boundaries
            obj_meta->rect_params.left = std::max(0.0f, new_left);
            obj_meta->rect_params.top = std::max(0.0f, new_top);
            obj_meta->rect_params.width = std::min(new_size, (float)frame_width - obj_meta->rect_params.left);
            obj_meta->rect_params.height = std::min(new_size, (float)frame_height - obj_meta->rect_params.top);
        }
    }
    return GST_PAD_PROBE_OK;
}

// ============================================================================
// PROBE 2: SGIE (Reads embeddings and matches faces)
// ============================================================================
static GstPadProbeReturn
sgie_src_pad_buffer_probe (GstPad * pad, GstPadProbeInfo * info, gpointer u_data)
{
    GstBuffer *buf = (GstBuffer *) info->data;
    NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
    if (!batch_meta) return GST_PAD_PROBE_OK;

    for (NvDsMetaList * l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
        NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) (l_frame->data);
        if (is_first_frame) { gettimeofday(&start_time, NULL); is_first_frame = false; }
        frame_count++;

        for (NvDsMetaList * l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
            NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) (l_obj->data);

            for (NvDsMetaList * l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next) {
                NvDsUserMeta *user_meta = (NvDsUserMeta *) (l_user->data);
                if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
                    NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *) user_meta->user_meta_data;
                    
                    if (tensor_meta->unique_id == 2) {
                        float *embeddings = (float *) tensor_meta->out_buf_ptrs_host[0];
                        if (!embeddings) {
                            static float temp_emb[512];
                            cudaMemcpy(temp_emb, tensor_meta->out_buf_ptrs_dev[0], 512 * sizeof(float), cudaMemcpyDeviceToHost);
                            embeddings = temp_emb;
                        }

                        // Run Matcher
                        std::string matched_name = recognize_face_gpu(embeddings);
                        std::cout << "MATCH FOUND: " << matched_name << std::endl;
                        
                        // Clean Text update for DS 8.0
                        if (obj_meta->text_params.display_text) {
                            g_free(obj_meta->text_params.display_text);
                            obj_meta->text_params.display_text = NULL;
                        }
                        obj_meta->text_params.display_text = g_strdup(matched_name.c_str());
                        obj_meta->text_params.font_params.font_name = (char*)"Serif";
                        obj_meta->text_params.font_params.font_size = 12;
                        obj_meta->text_params.font_params.font_color = {1.0, 1.0, 1.0, 1.0};
                    }
                }
            }
        }
    }
    return GST_PAD_PROBE_OK;
}

// ============================================================================
// UTILITY CALLBACKS
// ============================================================================
static void cb_newpad (GstElement *decodebin, GstPad *decoder_src_pad, gpointer data) {
    GstElement *muxer = (GstElement *) data;
    GstCaps *caps = gst_pad_get_current_caps (decoder_src_pad);
    if (!caps) caps = gst_pad_query_caps (decoder_src_pad, NULL);
    GstStructure *str = gst_caps_get_structure (caps, 0);
    const gchar *caps_name = gst_structure_get_name (str);

    if (g_str_has_prefix (caps_name, "video/x-raw")) {
        GstPad *muxer_sink_pad = gst_element_request_pad_simple (muxer, "sink_0");
        if (muxer_sink_pad) {
            GstPadLinkReturn ret = gst_pad_link (decoder_src_pad, muxer_sink_pad);
            if (!GST_PAD_LINK_SUCCESSFUL(ret))
                g_printerr ("[Decodebin] Pad link failed: %d\n", ret);
            gst_object_unref (muxer_sink_pad);
        }
    }
    gst_caps_unref (caps);
}

static gboolean bus_call (GstBus *bus, GstMessage *msg, gpointer data) {
    GMainLoop *loop = (GMainLoop *) data;
    switch (GST_MESSAGE_TYPE (msg)) {
        case GST_MESSAGE_EOS:
            g_print ("[Bus] End-of-stream.\n");
            g_main_loop_quit (loop);
            break;
        case GST_MESSAGE_ERROR: {
            gchar *debug = NULL;
            GError *error = NULL;
            gst_message_parse_error (msg, &error, &debug);
            g_printerr ("[Bus] ERROR from %s: %s\n",
                         GST_OBJECT_NAME (msg->src), error->message);
            if (debug) { g_printerr ("  Debug: %s\n", debug); g_free (debug); }
            g_error_free (error);
            g_main_loop_quit (loop);
            break;
        }
        default: break;
    }
    return TRUE;
}

// Helper: check if a string looks like a V4L2 device path
static gboolean is_v4l2_device (const char *input) {
    return g_str_has_prefix (input, "/dev/video");
}

// ============================================================================
// MAIN PIPELINE
// ============================================================================
int main (int argc, char *argv[]) {
    if (argc < 3) {
        g_printerr ("Usage: %s <uri-or-device> <display: 0=fakesink 1=eglglessink>\n"
                     "  URI mode:    %s file:///path/to/video.mp4 1\n"
                     "  Webcam mode: %s /dev/video0 1\n",
                     argv[0], argv[0], argv[0]);
        return -1;
    }

    const char *input = argv[1];
    int use_display = atoi(argv[2]);
    gboolean use_v4l2 = is_v4l2_device (input);

    gst_init (&argc, &argv);
    loop = g_main_loop_new (NULL, FALSE);

    GstElement *pipeline = gst_pipeline_new ("face-pipeline");
    GstElement *muxer    = gst_element_factory_make ("nvstreammux",    "stream-muxer");
    GstElement *pgie     = gst_element_factory_make ("nvinfer",        "pgie");
    GstElement *sgie     = gst_element_factory_make ("nvinfer",        "sgie");
    GstElement *nvvidconv= gst_element_factory_make ("nvvideoconvert", "conv");
    GstElement *nvosd    = gst_element_factory_make ("nvdsosd",        "osd");
    GstElement *sink     = gst_element_factory_make (use_display ? "nveglglessink" : "fakesink", "sink");

    if (!pipeline || !muxer || !pgie || !sgie || !nvvidconv || !nvosd || !sink) {
        g_printerr ("Failed to create one or more pipeline elements.\n");
        return -1;
    }

    // sync=FALSE for immediate rendering and lowest latency without clock drift
    g_object_set (G_OBJECT (sink), "sync", FALSE, NULL);
    g_object_set (G_OBJECT (pgie), "config-file-path", PGIE_CONFIG_FILE, NULL);
    g_object_set (G_OBJECT (sgie), "config-file-path", SGIE_CONFIG_FILE, NULL);

    if (use_v4l2) {
        g_print ("Starting pipeline in WEBCAM mode: %s\n", input);

        GstElement *v4l2src    = gst_element_factory_make ("v4l2src",         "v4l2-source");
        GstElement *capsfilter = gst_element_factory_make ("capsfilter",      "v4l2-caps");
        GstElement *nvvidconv2 = gst_element_factory_make ("nvvideoconvert",  "v4l2-nvconv");

        // Prefer NVIDIA GPU-accelerated nvjpegdec, fall back to CPU jpegdec if unavailable
        GstElement *jpegdec = gst_element_factory_make ("nvjpegdec", "nvjpeg-decoder");
        gboolean using_hw_jpeg = (jpegdec != NULL);
        if (!using_hw_jpeg) {
            g_print ("[Webcam] nvjpegdec not available, falling back to CPU jpegdec\n");
            jpegdec = gst_element_factory_make ("jpegdec", "jpeg-decoder");
        } else {
            g_print ("[Webcam] Using hardware-accelerated GPU JPEG decoder: nvjpegdec\n");
        }

        if (!v4l2src || !capsfilter || !jpegdec || !nvvidconv2) {
            g_printerr ("Failed to create v4l2 source elements.\n");
            return -1;
        }

        g_object_set (G_OBJECT (v4l2src), "device", input, NULL);

        // Request MJPG at 1280x720@30 from camera
        GstCaps *v4l2_caps = gst_caps_from_string (
            "image/jpeg, width=1280, height=720, framerate=30/1");
        g_object_set (G_OBJECT (capsfilter), "caps", v4l2_caps, NULL);
        gst_caps_unref (v4l2_caps);

        // Muxer: live-source=1 for webcam, match camera resolution
        g_object_set (G_OBJECT (muxer), "batch-size", 1,
                      "width", 1280, "height", 720,
                      "live-source", 1,
                      "batched-push-timeout", 40000, NULL);

        gst_bin_add_many (GST_BIN (pipeline),
                          v4l2src, capsfilter, jpegdec, nvvidconv2,
                          muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL);

        // Link source chain: v4l2src → caps → jpegdec → nvvideoconvert (GPU scale & NVMM)
        if (!gst_element_link_many (v4l2src, capsfilter, jpegdec, nvvidconv2, NULL)) {
            g_printerr ("Failed to link v4l2 source chain.\n");
            return -1;
        }

        // Manually link nvvideoconvert src → muxer sink_0
        GstPad *nvconv_src = gst_element_get_static_pad (nvvidconv2, "src");
        GstPad *muxer_sink = gst_element_request_pad_simple (muxer, "sink_0");
        if (gst_pad_link (nvconv_src, muxer_sink) != GST_PAD_LINK_OK) {
            g_printerr ("Failed to link nvvideoconvert to muxer.\n");
            return -1;
        }
        gst_object_unref (nvconv_src);
        gst_object_unref (muxer_sink);

    } else {
        // ---- URI PATH: uridecodebin (file/rtsp/http) ----
        g_print ("Starting pipeline in URI mode: %s\n", input);

        GstElement *source = gst_element_factory_make ("uridecodebin", "source");
        if (!source) {
            g_printerr ("Failed to create uridecodebin.\n");
            return -1;
        }

        g_object_set (G_OBJECT (source), "uri", input, NULL);
        g_signal_connect (source, "pad-added", G_CALLBACK (cb_newpad), muxer);

        g_object_set (G_OBJECT (muxer), "batch-size", 1,
                      "width", 1920, "height", 1080,
                      "batched-push-timeout", 40000, NULL);

        gst_bin_add_many (GST_BIN (pipeline),
                          source, muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL);
    }

    // Link inference chain: muxer → pgie → sgie → nvvidconv → osd → sink
    if (!gst_element_link_many (muxer, pgie, sgie, nvvidconv, nvosd, sink, NULL)) {
        g_printerr ("Failed to link pipeline elements.\n");
        return -1;
    }

    // Attach PGIE probe (Box expansion for ArcFace alignment)
    GstPad *pgie_src_pad = gst_element_get_static_pad (pgie, "src");
    gst_pad_add_probe (pgie_src_pad, GST_PAD_PROBE_TYPE_BUFFER, pgie_src_pad_buffer_probe, NULL, NULL);
    gst_object_unref (pgie_src_pad);

    // Attach SGIE probe (Embedding extraction + matching)
    GstPad *sgie_src_pad = gst_element_get_static_pad (sgie, "src");
    gst_pad_add_probe (sgie_src_pad, GST_PAD_PROBE_TYPE_BUFFER, sgie_src_pad_buffer_probe, NULL, NULL);
    gst_object_unref (sgie_src_pad);

    GstBus *bus = gst_element_get_bus (pipeline);
    guint bus_watch_id = gst_bus_add_watch (bus, bus_call, loop);
    gst_object_unref (bus);

    init_face_database ("known_faces.bin");

    g_print ("Starting pipeline ...\n");
    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    g_main_loop_run (loop);

    // --- Cleanup ---
    struct timeval end_time;
    gettimeofday (&end_time, NULL);
    double elapsed = (end_time.tv_sec - start_time.tv_sec)
                   + (end_time.tv_usec - start_time.tv_usec) / 1e6;

    g_print ("\n=== Done ===\n");
    g_print ("Frames   : %u\n", frame_count);
    g_print ("Time     : %.2f s\n", elapsed);
    if (elapsed > 0.0)
        g_print ("FPS      : %.2f\n", frame_count / elapsed);

    cleanup_face_database ();
    gst_element_set_state (pipeline, GST_STATE_NULL);
    g_source_remove (bus_watch_id);
    gst_object_unref (pipeline);
    g_main_loop_unref (loop);

    return 0;
}