// // nvdsparsebbox_scrfd.cpp
// // DeepStream 7.1 x86 — InsightFace SCRFD det_500m parser
// //
// // Uses det_500m_explicit.onnx which has outputs reshaped to [1, N, C]:
// //   443_batched: [1, 12800, 1]  stride-8  scores
// //   446_batched: [1, 12800, 4]  stride-8  bboxes (ltrb in stride units)
// //   468_batched: [1,  3200, 1]  stride-16 scores
// //   471_batched: [1,  3200, 4]  stride-16 bboxes
// //   493_batched: [1,   800, 1]  stride-32 scores
// //   496_batched: [1,   800, 4]  stride-32 bboxes
// //
// // TensorRT with explicit [1,N,C] shape stores buffer as flat row-major:
// //   scores[k]       → anchor k confidence  (stride over 1)
// //   bboxes[k*4 + c] → anchor k, coord c    (stride over 4)

// #include "nvdsinfer_custom_impl.h"
// #include <algorithm>
// #include <cmath>
// #include <iostream>
// #include <numeric>
// #include <string>
// #include <vector>

// static inline float clamp(float v, float lo, float hi)
// {
//     return v < lo ? lo : (v > hi ? hi : v);
// }

// static float iou(const NvDsInferParseObjectInfo& a,
//                  const NvDsInferParseObjectInfo& b)
// {
//     const float ax2 = a.left + a.width,  ay2 = a.top + a.height;
//     const float bx2 = b.left + b.width,  by2 = b.top + b.height;
//     const float ix1 = std::max(a.left, b.left);
//     const float iy1 = std::max(a.top,  b.top);
//     const float ix2 = std::min(ax2, bx2);
//     const float iy2 = std::min(ay2, by2);
//     const float iw  = std::max(0.f, ix2 - ix1);
//     const float ih  = std::max(0.f, iy2 - iy1);
//     const float inter = iw * ih;
//     const float uni   = a.width * a.height + b.width * b.height - inter;
//     return (uni > 0.f) ? inter / uni : 0.f;
// }

// static std::vector<NvDsInferParseObjectInfo>
// greedyNMS(std::vector<NvDsInferParseObjectInfo>& dets, float iouThresh)
// {
//     std::vector<int> idx(dets.size());
//     std::iota(idx.begin(), idx.end(), 0);
//     std::sort(idx.begin(), idx.end(), [&](int a, int b) {
//         return dets[a].detectionConfidence > dets[b].detectionConfidence;
//     });
//     std::vector<bool> suppressed(dets.size(), false);
//     std::vector<NvDsInferParseObjectInfo> out;
//     out.reserve(dets.size());
//     for (size_t i = 0; i < idx.size(); ++i) {
//         const int ii = idx[i];
//         if (suppressed[ii]) continue;
//         out.push_back(dets[ii]);
//         for (size_t j = i + 1; j < idx.size(); ++j) {
//             const int jj = idx[j];
//             if (!suppressed[jj] && iou(dets[ii], dets[jj]) > iouThresh)
//                 suppressed[jj] = true;
//         }
//     }
//     return out;
// }

// extern "C" bool NvDsInferParseCustomSCRFD(
//     std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
//     NvDsInferNetworkInfo             const& networkInfo,
//     NvDsInferParseDetectionParams    const& detectionParams,
//     std::vector<NvDsInferParseObjectInfo>&  objectList)
// {
//     const float netW = static_cast<float>(networkInfo.width);
//     const float netH = static_cast<float>(networkInfo.height);

//     struct HeadInfo { int stride; const char* score_name; const char* bbox_name; };
//     static const HeadInfo HEADS[3] = {
//         {  8, "443_batched", "446_batched" },
//         { 16, "468_batched", "471_batched" },
//         { 32, "493_batched", "496_batched" },
//     };
//     static const int NUM_ANCHORS = 2;

//     const NvDsInferLayerInfo* score_layer[3] = {};
//     const NvDsInferLayerInfo* bbox_layer [3] = {};
//     for (const auto& layer : outputLayersInfo) {
//         const std::string n = layer.layerName;
//         for (int i = 0; i < 3; ++i) {
//             if (n == HEADS[i].score_name) score_layer[i] = &layer;
//             if (n == HEADS[i].bbox_name)  bbox_layer [i] = &layer;
//         }
//     }
//     for (int i = 0; i < 3; ++i) {
//         if (!score_layer[i] || !bbox_layer[i]) {
//             std::cerr << "[SCRFD] ERROR: missing blob for stride "
//                       << HEADS[i].stride << "\n";
//             return false;
//         }
//     }

//     // Print dims once to confirm TRT is now seeing [1, N, C]
//     static bool dims_printed = false;
//     if (!dims_printed) {
//         dims_printed = true;
//         for (int i = 0; i < 3; ++i) {
//             const auto& sd = score_layer[i]->inferDims;
//             const auto& bd = bbox_layer[i]->inferDims;
//             std::cout << "[SCRFD DIMS] stride=" << HEADS[i].stride
//                       << "  score_dims=[";
//             for (int d = 0; d < sd.numDims; ++d)
//                 std::cout << sd.d[d] << (d+1<sd.numDims ? "," : "");
//             std::cout << "]  bbox_dims=[";
//             for (int d = 0; d < bd.numDims; ++d)
//                 std::cout << bd.d[d] << (d+1<bd.numDims ? "," : "");
//             std::cout << "]\n";
//         }
//     }

//     const float confThresh = detectionParams.perClassPreclusterThreshold[0];
//     std::vector<NvDsInferParseObjectInfo> candidates;
//     candidates.reserve(512);

//     for (int i = 0; i < 3; ++i) {
//         const int   stride = HEADS[i].stride;
//         const int   grid_h = (int)netH / stride;
//         const int   grid_w = (int)netW / stride;
//         const float* scores = static_cast<const float*>(score_layer[i]->buffer);
//         const float* bboxes = static_cast<const float*>(bbox_layer[i]->buffer);

//         for (int y = 0; y < grid_h; ++y) {
//             for (int x = 0; x < grid_w; ++x) {
//                 for (int a = 0; a < NUM_ANCHORS; ++a) {
//                     const int   k  = (y * grid_w + x) * NUM_ANCHORS + a;
//                     const float sc = scores[k];
//                     if (sc < confThresh) continue;

//                     // ltrb in stride units → multiply by stride for pixels
//                     const float l = bboxes[k * 4 + 0] * stride;
//                     const float t = bboxes[k * 4 + 1] * stride;
//                     const float r = bboxes[k * 4 + 2] * stride;
//                     const float b = bboxes[k * 4 + 3] * stride;

//                     const float cx = (x + 0.5f) * stride;
//                     const float cy = (y + 0.5f) * stride;
//                     const float x1 = cx - l;
//                     const float y1 = cy - t;
//                     const float x2 = cx + r;
//                     const float y2 = cy + b;
//                     const float w  = x2 - x1;
//                     const float h  = y2 - y1;
//                     if (w <= 0.f || h <= 0.f) continue;

//                     NvDsInferParseObjectInfo obj{};
//                     obj.classId             = 0;
//                     obj.detectionConfidence = sc;
//                     obj.left   = clamp(x1, 0.f, netW - 1.f);
//                     obj.top    = clamp(y1, 0.f, netH - 1.f);
//                     obj.width  = clamp(w,  1.f, netW - obj.left);
//                     obj.height = clamp(h,  1.f, netH - obj.top);
//                     candidates.push_back(obj);
//                 }
//             }
//         }
//     }

//     objectList = greedyNMS(candidates, 0.4f);

//     std::cout << "[SCRFD] candidates=" << candidates.size()
//               << "  after_NMS=" << objectList.size() << "\n";
//     for (size_t i = 0; i < objectList.size(); ++i) {
//         const auto& o = objectList[i];
//         std::cout << "[SCRFD]  face[" << i << "] conf=" << o.detectionConfidence
//                   << " left=" << o.left << " top=" << o.top
//                   << " w=" << o.width << " h=" << o.height << "\n";
//     }

//     return true;
// }



// #include "nvdsinfer_custom_impl.h"
// #include <algorithm>
// #include <cmath>
// #include <iostream>
// #include <numeric>
// #include <string>
// #include <vector>

// /* * SCRFD Landmark output mapping:
//  * Stride 8:  447_batched [1, 12800, 10]
//  * Stride 16: 472_batched [1, 3200, 10]
//  * Stride 32: 497_batched [1, 800, 10]
//  */

// static inline float clamp(float v, float lo, float hi) {
//     return v < lo ? lo : (v > hi ? hi : v);
// }

// static float iou(const NvDsInferParseObjectInfo& a, const NvDsInferParseObjectInfo& b) {
//     const float ax2 = a.left + a.width, ay2 = a.top + a.height;
//     const float bx2 = b.left + b.width, by2 = b.top + b.height;
//     const float ix1 = std::max(a.left, b.left);
//     const float iy1 = std::max(a.top, b.top);
//     const float ix2 = std::min(ax2, bx2);
//     const float iy2 = std::min(ay2, by2);
//     const float iw = std::max(0.f, ix2 - ix1);
//     const float ih = std::max(0.f, iy2 - iy1);
//     const float inter = iw * ih;
//     const float uni = a.width * a.height + b.width * b.height - inter;
//     return (uni > 0.f) ? inter / uni : 0.f;
// }

// static std::vector<NvDsInferParseObjectInfo> greedyNMS(std::vector<NvDsInferParseObjectInfo>& dets, float iouThresh) {
//     std::vector<int> idx(dets.size());
//     std::iota(idx.begin(), idx.end(), 0);
//     std::sort(idx.begin(), idx.end(), [&](int a, int b) {
//         return dets[a].detectionConfidence > dets[b].detectionConfidence;
//     });
//     std::vector<bool> suppressed(dets.size(), false);
//     std::vector<NvDsInferParseObjectInfo> out;
//     out.reserve(dets.size());
//     for (size_t i = 0; i < idx.size(); ++i) {
//         const int ii = idx[i];
//         if (suppressed[ii]) continue;
//         out.push_back(dets[ii]);
//         for (size_t j = i + 1; j < idx.size(); ++j) {
//             const int jj = idx[j];
//             if (!suppressed[jj] && iou(dets[ii], dets[jj]) > iouThresh)
//                 suppressed[jj] = true;
//         }
//     }
//     return out;
// }

// extern "C" bool NvDsInferParseCustomSCRFD(
//     std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
//     NvDsInferNetworkInfo const& networkInfo,
//     NvDsInferParseDetectionParams const& detectionParams,
//     std::vector<NvDsInferParseObjectInfo>& objectList) 
// {
//     const float netW = static_cast<float>(networkInfo.width);
//     const float netH = static_cast<float>(networkInfo.height);

//     struct HeadInfo { 
//         int stride; 
//         const char* score_name; 
//         const char* bbox_name; 
//         const char* kps_name; 
//     };

//     static const HeadInfo HEADS[3] = {
//         { 8,  "443_batched", "446_batched", "447_batched" },
//         { 16, "468_batched", "471_batched", "472_batched" },
//         { 32, "493_batched", "496_batched", "497_batched" },
//     };
//     static const int NUM_ANCHORS = 2;

//     const NvDsInferLayerInfo* score_layer[3] = {nullptr};
//     const NvDsInferLayerInfo* bbox_layer[3] = {nullptr};
//     const NvDsInferLayerInfo* kps_layer[3] = {nullptr};

//     for (const auto& layer : outputLayersInfo) {
//         for (int i = 0; i < 3; ++i) {
//             if (layer.layerName == std::string(HEADS[i].score_name)) score_layer[i] = &layer;
//             if (layer.layerName == std::string(HEADS[i].bbox_name)) bbox_layer[i] = &layer;
//             if (layer.layerName == std::string(HEADS[i].kps_name)) kps_layer[i] = &layer;
//         }
//     }

//     const float confThresh = detectionParams.perClassPreclusterThreshold[0];
//     std::vector<NvDsInferParseObjectInfo> candidates;

//     for (int i = 0; i < 3; ++i) {
//         if (!score_layer[i] || !bbox_layer[i] || !kps_layer[i]) continue;

//         const int stride = HEADS[i].stride;
//         const int grid_h = (int)netH / stride;
//         const int grid_w = (int)netW / stride;
//         const float* scores = static_cast<const float*>(score_layer[i]->buffer);
//         const float* bboxes = static_cast<const float*>(bbox_layer[i]->buffer);
//         const float* kpss = static_cast<const float*>(kps_layer[i]->buffer);

//         for (int y = 0; y < grid_h; ++y) {
//             for (int x = 0; x < grid_w; ++x) {
//                 for (int a = 0; a < NUM_ANCHORS; ++a) {
//                     const int k = (y * grid_w + x) * NUM_ANCHORS + a;
//                     const float sc = scores[k];
//                     if (sc < confThresh) continue;

//                     const float cx = (x + 0.5f) * stride;
//                     const float cy = (y + 0.5f) * stride;

//                     // Bbox Parsing
//                     const float l = bboxes[k * 4 + 0] * stride;
//                     const float t = bboxes[k * 4 + 1] * stride;
//                     const float r = bboxes[k * 4 + 2] * stride;
//                     const float b = bboxes[k * 4 + 3] * stride;

//                     NvDsInferParseObjectInfo obj{};
//                     obj.classId = 0;
//                     obj.detectionConfidence = sc;
//                     obj.left = clamp(cx - l, 0.f, netW - 1.f);
//                     obj.top = clamp(cy - t, 0.f, netH - 1.f);
//                     obj.width = clamp((cx + r) - obj.left, 1.f, netW - obj.left);
//                     obj.height = clamp((cy + b) - obj.top, 1.f, netH - obj.top);

//                     /* * LANDMARK PARSING (5 Points: LE, RE, Nose, LM, RM)
//                      * InsightFace SCRFD outputs landmarks as offsets from anchor center
//                      */
//                     float landmarks[10];
//                     for (int n = 0; n < 5; ++n) {
//                         float kpx = cx + kpss[k * 10 + n * 2 + 0] * stride;
//                         float kpy = cy + kpss[k * 10 + n * 2 + 1] * stride;
//                         landmarks[n * 2 + 0] = clamp(kpx, 0.f, netW - 1.f);
//                         landmarks[n * 2 + 1] = clamp(kpy, 0.f, netH - 1.f);
//                     }

//                     /* * NOTE: To use these landmarks for Affine Warp in DeepStream, 
//                      * you should attach them as NvDsUserMeta to the object in a 
//                      * separate GStreamer probe. 
//                      */

//                     candidates.push_back(obj);
//                 }
//             }
//         }
//     }

//     objectList = greedyNMS(candidates, 0.4f);
//     return true;
// }


// #include "nvdsinfer_custom_impl.h"
// #include <algorithm>
// #include <cmath>
// #include <numeric>
// #include <vector>

// static inline float clamp(float v, float lo, float hi) {
//     return v < lo ? lo : (v > hi ? hi : v);
// }

// extern "C" bool NvDsInferParseCustomSCRFD(
//     std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
//     NvDsInferNetworkInfo const& networkInfo,
//     NvDsInferParseDetectionParams const& detectionParams,
//     std::vector<NvDsInferParseObjectInfo>& objectList) 
// {
//     const float netW = static_cast<float>(networkInfo.width);
//     const float netH = static_cast<float>(networkInfo.height);

//     struct HeadInfo { int stride; const char *s, *b, *k; };
//     static const HeadInfo HEADS[3] = {
//         { 8,  "443_batched", "446_batched", "447_batched" },
//         { 16, "468_batched", "471_batched", "472_batched" },
//         { 32, "493_batched", "496_batched", "497_batched" },
//     };

//     const float confThresh = detectionParams.perClassPreclusterThreshold[0];
//     std::vector<NvDsInferParseObjectInfo> candidates;

//     for (const auto& h : HEADS) {
//         const NvDsInferLayerInfo *sl=nullptr, *bl=nullptr, *kl=nullptr;
//         for (auto& l : outputLayersInfo) {
//             if (l.layerName == std::string(h.s)) sl = &l;
//             if (l.layerName == std::string(h.b)) bl = &l;
//             if (l.layerName == std::string(h.k)) kl = &l;
//         }
//         if (!sl || !bl || !kl) continue;

//         const float* scores = (float*)sl->buffer;
//         const float* bboxes = (float*)bl->buffer;
//         const float* kpss = (float*)kl->buffer;

//         for (int i = 0; i < (int)sl->inferDims.d[0]; i++) {
//             if (scores[i] < confThresh) continue;

//             int anchor_idx = i / 2;
//             int grid_w = (int)netW / h.stride;
//             float cx = (anchor_idx % grid_w + 0.5f) * h.stride;
//             float cy = (anchor_idx / grid_w + 0.5f) * h.stride;

//             NvDsInferParseObjectInfo obj{};
//             obj.classId = 0;
//             obj.detectionConfidence = scores[i];
//             obj.left = clamp(cx - bboxes[i*4+0] * h.stride, 0.f, netW - 1.f);
//             obj.top = clamp(cy - bboxes[i*4+1] * h.stride, 0.f, netH - 1.f);
//             obj.width = clamp((cx + bboxes[i*4+2] * h.stride) - obj.left, 1.f, netW - obj.left);
//             obj.height = clamp((cy + bboxes[i*4+3] * h.stride) - obj.top, 1.f, netH - obj.top);

//             /* Attach first 3 landmarks to 'reserved' to pass to the pipeline */
//             // Landmark 1 (Left Eye)
//             obj.reserved[0] = cx + kpss[i*10 + 0] * h.stride;
//             obj.reserved[1] = cy + kpss[i*10 + 1] * h.stride;
//             // Landmark 2 (Right Eye)
//             obj.reserved[2] = cx + kpss[i*10 + 2] * h.stride;

//             candidates.push_back(obj);
//         }
//     }
//     objectList = candidates; // Add NMS here
//     return true;
// }


#include "nvdsinfer_custom_impl.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static inline float clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" bool NvDsInferParseCustomSCRFD(
    std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams,
    std::vector<NvDsInferParseObjectInfo>& objectList) 
{
    const float netW = static_cast<float>(networkInfo.width);
    const float netH = static_cast<float>(networkInfo.height);

    struct HeadInfo { 
        int stride; 
        const char* score_name; 
        const char* bbox_name; 
        const char* kps_name; 
    };

    // Mapping to your specific ONNX layer names
    static const HeadInfo HEADS[3] = {
        { 8,  "443_batched", "446_batched", "449_batched" },
        { 16, "468_batched", "471_batched", "474_batched" },
        { 32, "493_batched", "496_batched", "499_batched" },
    };

    const float confThresh = detectionParams.perClassPreclusterThreshold[0];
    std::vector<NvDsInferParseObjectInfo> candidates;

    for (const auto& h : HEADS) {
        const NvDsInferLayerInfo *sl=nullptr, *bl=nullptr, *kl=nullptr;
        for (auto& l : outputLayersInfo) {
            // Using correct member names from HeadInfo struct
            if (l.layerName == std::string(h.score_name)) sl = &l;
            if (l.layerName == std::string(h.bbox_name)) bl = &l;
            if (l.layerName == std::string(h.kps_name)) kl = &l;
        }
        
        if (!sl || !bl || !kl) continue;

        const float* scores = (float*)sl->buffer;
        const float* bboxes = (float*)bl->buffer;
        const float* kpss = (float*)kl->buffer;

        int num_anchors = (int)sl->inferDims.d[0];

        for (int i = 0; i < num_anchors; i++) {
            if (scores[i] < confThresh) continue;

            int anchor_idx = i / 2;
            int grid_w = (int)netW / h.stride;
            float cx = (anchor_idx % grid_w + 0.5f) * h.stride;
            float cy = (anchor_idx / grid_w + 0.5f) * h.stride;

            NvDsInferParseObjectInfo obj{};
            obj.classId = 0;
            obj.detectionConfidence = scores[i];
            
            obj.left = clamp(cx - bboxes[i*4+0] * h.stride, 0.f, netW - 1.f);
            obj.top = clamp(cy - bboxes[i*4+1] * h.stride, 0.f, netH - 1.f);
            obj.width = clamp((cx + bboxes[i*4+2] * h.stride) - obj.left, 1.f, netW - obj.left);
            obj.height = clamp((cy + bboxes[i*4+3] * h.stride) - obj.top, 1.f, netH - obj.top);

            candidates.push_back(obj);
        }
    }

    objectList = candidates; 
    return true;
}