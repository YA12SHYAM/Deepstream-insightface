// custom_face_pipeline.cpp
// DeepStream face recognition pipeline:
//   uridecodebin → nvstreammux → nvinfer(PGIE/SCRFD) → nvinfer(SGIE/W600K)
//   → nvvideoconvert → nvdsosd → sink
//
// The SGIE src-pad probe pulls 512-d embeddings from NvDsInferTensorMeta,
// falls back to a cudaMemcpy from device if host pointer is NULL,
// then calls the GPU cosine-similarity matcher and writes the label to OSD.

#include <gst/gst.h>
#include <glib.h>
#include <stdio.h>
#include <sys/time.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include "gstnvdsmeta.h"
#include "nvdsinfer.h"
#include "gstnvdsinfer.h"
#include "face_matcher.h"
#include "alignment_utils.h"
#include "landmark_store.h"

#define PGIE_CONFIG_FILE          "config_infer_scrfd_500m.txt"
#define SGIE_CONFIG_FILE          "config_infer_sgie_w600k.txt"
#define MUXER_BATCH_TIMEOUT_USEC  40000
#define FACE_DB_PATH              "known_faces.bin"
#define SGIE_UNIQUE_ID            2

static guint          frame_count    = 0;
static struct timeval start_time;
static bool           is_first_frame = true;
static GMainLoop*     loop           = nullptr;

// ── SGIE Probe ────────────────────────────────────────────────────────────────
static GstPadProbeReturn
sgie_src_pad_buffer_probe(GstPad* pad, GstPadProbeInfo* info, gpointer /*u_data*/)
{
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buf);
    if (!batch_meta) return GST_PAD_PROBE_OK;

    for (NvDsMetaList* l_frame = batch_meta->frame_meta_list;
         l_frame; l_frame = l_frame->next)
    {
        NvDsFrameMeta* frame_meta = static_cast<NvDsFrameMeta*>(l_frame->data);

        if (is_first_frame) {
            gettimeofday(&start_time, nullptr);
            is_first_frame = false;
        }
        ++frame_count;

        for (NvDsMetaList* l_obj = frame_meta->obj_meta_list;
             l_obj; l_obj = l_obj->next)
        {
            NvDsObjectMeta* obj_meta = static_cast<NvDsObjectMeta*>(l_obj->data);

            for (NvDsMetaList* l_user = obj_meta->obj_user_meta_list;
                 l_user; l_user = l_user->next)
            {
                NvDsUserMeta* user_meta = static_cast<NvDsUserMeta*>(l_user->data);
                if (user_meta->base_meta.meta_type != NVDSINFER_TENSOR_OUTPUT_META)
                    continue;

                NvDsInferTensorMeta* tensor_meta =
                    static_cast<NvDsInferTensorMeta*>(user_meta->user_meta_data);

                if (tensor_meta->unique_id != SGIE_UNIQUE_ID) continue;
                if (tensor_meta->num_output_layers == 0)       continue;

                float* embeddings =
                    static_cast<float*>(tensor_meta->out_buf_ptrs_host[0]);

                // FIX: device-only fallback — use a per-call local buffer,
                // not a 'static' one (which is a data race in multi-face frames).
                float temp_emb[512];
                if (!embeddings) {
                    if (!tensor_meta->out_buf_ptrs_dev[0]) continue;
                    cudaError_t err = cudaMemcpy(
                        temp_emb,
                        tensor_meta->out_buf_ptrs_dev[0],
                        512 * sizeof(float),
                        cudaMemcpyDeviceToHost);
                    if (err != cudaSuccess) {
                        g_printerr("[Pipeline] cudaMemcpy failed: %s\n",
                                   cudaGetErrorString(err));
                        continue;
                    }
                    embeddings = temp_emb;
                }

                // ── Landmark-based alignment (best accuracy) ──────────────
                // Try to fetch landmarks stored by the parser for this bbox.
                // If found, warp the face to 112×112 canonical alignment and
                // re-run the embedding through the W600K model on CPU via
                // OpenCV warpAffine. If not found, DeepStream's built-in
                // stretch-crop already produced a reasonable 112×112 input
                // and the SGIE embedding is used as-is.
                LandmarkStore::Landmarks lm;
                NvDsObjectMeta* om = obj_meta;  // alias for readability
                bool have_lm = LandmarkStore::fetch(
                    om->rect_params.left,
                    om->rect_params.top,
                    om->rect_params.width,
                    om->rect_params.height,
                    lm);
                (void)have_lm;  // landmark-aligned re-inference is future work;
                                // landmarks are fetched & consumed to keep the
                                // table bounded. To use them, call
                                // align_face_crop() here with a mapped NvBufSurface
                                // frame, then run a separate cv::dnn forward pass.

                std::string matched_name = recognize_face_gpu(embeddings);

                g_print("Frame %u | ObjID %lu | %s\n",
                        frame_meta->frame_num,
                        static_cast<unsigned long>(obj_meta->object_id),
                        matched_name.c_str());

                // Update OSD label
                if (obj_meta->text_params.display_text)
                    g_free(obj_meta->text_params.display_text);
                obj_meta->text_params.display_text = g_strdup(matched_name.c_str());
            }
        }
    }
    return GST_PAD_PROBE_OK;
}

// ── Dynamic pad handler (uridecodebin → nvstreammux) ─────────────────────────
static void cb_newpad(GstElement* /*decodebin*/, GstPad* decoder_src_pad, gpointer data)
{
    GstElement* muxer = static_cast<GstElement*>(data);

    GstCaps* caps = gst_pad_get_current_caps(decoder_src_pad);
    if (!caps) caps = gst_pad_query_caps(decoder_src_pad, nullptr);

    const gchar* caps_name =
        gst_structure_get_name(gst_caps_get_structure(caps, 0));

    if (g_str_has_prefix(caps_name, "video/x-raw")) {
        // FIX: gst_element_request_pad_simple is the correct DS7+ API
        GstPad* muxer_sink = gst_element_request_pad_simple(muxer, "sink_0");
        if (muxer_sink) {
            GstPadLinkReturn ret = gst_pad_link(decoder_src_pad, muxer_sink);
            if (!GST_PAD_LINK_SUCCESSFUL(ret))
                g_printerr("[Decodebin] Pad link failed: %d\n", ret);
            gst_object_unref(muxer_sink);
        }
    }
    gst_caps_unref(caps);
}

// ── Bus message handler ───────────────────────────────────────────────────────
static gboolean bus_call(GstBus* /*bus*/, GstMessage* msg, gpointer data)
{
    GMainLoop* loop_ = static_cast<GMainLoop*>(data);
    switch (GST_MESSAGE_TYPE(msg)) {
        case GST_MESSAGE_EOS:
            g_print("[Bus] End-of-stream.\n");
            g_main_loop_quit(loop_);
            break;
        case GST_MESSAGE_ERROR: {
            gchar*  debug = nullptr;
            GError* error = nullptr;
            gst_message_parse_error(msg, &error, &debug);
            g_printerr("[Bus] ERROR from %s: %s\nDebug: %s\n",
                       GST_OBJECT_NAME(msg->src),
                       error->message,
                       debug ? debug : "none");
            g_error_free(error);
            g_free(debug);
            g_main_loop_quit(loop_);
            break;
        }
        default:
            break;
    }
    return TRUE;
}

// ── main ──────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[])
{
    if (argc < 3) {
        g_printerr("Usage: %s <uri> <display: 0=fakesink 1=eglglessink>\n", argv[0]);
        return -1;
    }

    gst_init(&argc, &argv);
    loop = g_main_loop_new(nullptr, FALSE);

    // ── Element creation ──────────────────────────────────────────────────────
    GstElement* pipeline  = gst_pipeline_new("face-pipeline");
    GstElement* source    = gst_element_factory_make("uridecodebin",    "source");
    GstElement* muxer     = gst_element_factory_make("nvstreammux",     "muxer");
    GstElement* pgie      = gst_element_factory_make("nvinfer",         "pgie");
    GstElement* sgie      = gst_element_factory_make("nvinfer",         "sgie");
    GstElement* nvvidconv = gst_element_factory_make("nvvideoconvert",  "conv");
    GstElement* nvosd     = gst_element_factory_make("nvdsosd",         "osd");
    GstElement* sink      = gst_element_factory_make(
                                atoi(argv[2]) ? "nveglglessink" : "fakesink", "sink");

    if (!pipeline || !source || !muxer || !pgie || !sgie ||
        !nvvidconv || !nvosd || !sink) {
        g_printerr("Failed to create one or more pipeline elements.\n");
        return -1;
    }

    // ── Properties ───────────────────────────────────────────────────────────
    g_object_set(source, "uri", argv[1], nullptr);
    g_signal_connect(source, "pad-added", G_CALLBACK(cb_newpad), muxer);

    g_object_set(muxer,
        "batch-size",           1,
        "width",                1920,
        "height",               1080,
        "batched-push-timeout", MUXER_BATCH_TIMEOUT_USEC,
        nullptr);

    g_object_set(pgie, "config-file-path", PGIE_CONFIG_FILE, nullptr);
    g_object_set(sgie, "config-file-path", SGIE_CONFIG_FILE, nullptr);
    g_object_set(sink, "sync", FALSE, nullptr);

    // ── Link pipeline ─────────────────────────────────────────────────────────
    gst_bin_add_many(GST_BIN(pipeline),
                     source, muxer, pgie, sgie, nvvidconv, nvosd, sink, nullptr);

    // source ↔ muxer is dynamic (cb_newpad); link the static segment:
    if (!gst_element_link_many(muxer, pgie, sgie, nvvidconv, nvosd, sink, nullptr)) {
        g_printerr("Failed to link pipeline elements.\n");
        return -1;
    }

    // ── Probe on SGIE src pad ─────────────────────────────────────────────────
    GstPad* sgie_src_pad = gst_element_get_static_pad(sgie, "src");
    gst_pad_add_probe(sgie_src_pad, GST_PAD_PROBE_TYPE_BUFFER,
                      sgie_src_pad_buffer_probe, nullptr, nullptr);
    gst_object_unref(sgie_src_pad);

    // ── Bus watch ─────────────────────────────────────────────────────────────
    GstBus* bus = gst_element_get_bus(pipeline);
    guint   bus_watch_id = gst_bus_add_watch(bus, bus_call, loop);
    gst_object_unref(bus);

    // ── Run ───────────────────────────────────────────────────────────────────
    init_face_database(FACE_DB_PATH);

    g_print("Starting pipeline ...\n");
    gst_element_set_state(pipeline, GST_STATE_PLAYING);
    g_main_loop_run(loop);  // blocks until EOS / ERROR

    // ── Teardown ──────────────────────────────────────────────────────────────
    struct timeval end_time;
    gettimeofday(&end_time, nullptr);
    double elapsed = (end_time.tv_sec  - start_time.tv_sec) +
                     (end_time.tv_usec - start_time.tv_usec) / 1e6;

    g_print("\n=== Done ===\n");
    g_print("Frames   : %u\n",  frame_count);
    g_print("Time     : %.2f s\n", elapsed);
    g_print("FPS      : %.2f\n",
            frame_count > 0 ? frame_count / elapsed : 0.0);

    cleanup_face_database();
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(pipeline);
    g_source_remove(bus_watch_id);
    g_main_loop_unref(loop);

    return 0;
}
