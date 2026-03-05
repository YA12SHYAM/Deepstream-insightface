// nvdsparsebbox_scrfd.cpp
// DeepStream SCRFD det_500m bbox + landmark parser.
//
// Expected output blobs (explicit-batch ONNX, [1, N, C] layout):
//   Stride 8:  443_batched [1,12800,1]  446_batched [1,12800,4]  447_batched [1,12800,10]
//   Stride 16: 468_batched [1, 3200,1]  471_batched [1, 3200,4]  472_batched [1, 3200,10]
//   Stride 32: 493_batched [1,  800,1]  496_batched [1,  800,4]  497_batched [1,  800,10]
//
// NvDsInferLayerInfo::inferDims for a [1,N,C] blob has numDims==2: d[0]=N, d[1]=C.

#include "nvdsinfer_custom_impl.h"
#include "landmark_store.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

static inline float clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ── NMS ──────────────────────────────────────────────────────────────────────
static float iou(const NvDsInferParseObjectInfo& a, const NvDsInferParseObjectInfo& b) {
    const float ax2 = a.left + a.width,  ay2 = a.top + a.height;
    const float bx2 = b.left + b.width,  by2 = b.top + b.height;
    const float iw  = std::max(0.f, std::min(ax2, bx2) - std::max(a.left, b.left));
    const float ih  = std::max(0.f, std::min(ay2, by2) - std::max(a.top,  b.top));
    const float inter = iw * ih;
    const float uni   = a.width * a.height + b.width * b.height - inter;
    return (uni > 0.f) ? inter / uni : 0.f;
}

static std::vector<NvDsInferParseObjectInfo>
greedyNMS(std::vector<NvDsInferParseObjectInfo>& dets, float iouThresh) {
    std::vector<int> idx(dets.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return dets[a].detectionConfidence > dets[b].detectionConfidence;
    });
    std::vector<bool> suppressed(dets.size(), false);
    std::vector<NvDsInferParseObjectInfo> out;
    out.reserve(dets.size());
    for (size_t i = 0; i < idx.size(); ++i) {
        if (suppressed[idx[i]]) continue;
        out.push_back(dets[idx[i]]);
        for (size_t j = i + 1; j < idx.size(); ++j)
            if (!suppressed[idx[j]] && iou(dets[idx[i]], dets[idx[j]]) > iouThresh)
                suppressed[idx[j]] = true;
    }
    return out;
}

// ── Parser ────────────────────────────────────────────────────────────────────
extern "C" bool NvDsInferParseCustomSCRFD(
    std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo             const& networkInfo,
    NvDsInferParseDetectionParams    const& detectionParams,
    std::vector<NvDsInferParseObjectInfo>&  objectList)
{
    const float netW = static_cast<float>(networkInfo.width);
    const float netH = static_cast<float>(networkInfo.height);

    struct HeadInfo {
        int         stride;
        const char *score_name, *bbox_name, *kps_name;
    };
    static const HeadInfo HEADS[3] = {
        {  8, "443_batched", "446_batched", "447_batched" },
        { 16, "468_batched", "471_batched", "472_batched" },
        { 32, "493_batched", "496_batched", "497_batched" },
    };
    static constexpr int NUM_ANCHORS = 2;

    const float confThresh = detectionParams.perClassPreclusterThreshold[0];
    std::vector<NvDsInferParseObjectInfo> candidates;
    candidates.reserve(512);

    for (const auto& h : HEADS) {
        const NvDsInferLayerInfo *sl = nullptr, *bl = nullptr, *kl = nullptr;
        for (const auto& layer : outputLayersInfo) {
            const std::string n = layer.layerName;
            if (n == h.score_name) sl = &layer;
            if (n == h.bbox_name)  bl = &layer;
            if (n == h.kps_name)   kl = &layer;
        }
        // Skip stride if any blob is missing (parser is still usable without kps)
        if (!sl || !bl) continue;

        // FIX: inferDims.d[0] = N (total anchors for this stride, already flattened)
        const int total_anchors = static_cast<int>(sl->inferDims.d[0]);
        const int grid_w = static_cast<int>(netW) / h.stride;
        const float* scores = static_cast<const float*>(sl->buffer);
        const float* bboxes = static_cast<const float*>(bl->buffer);
        const float* kpss   = kl ? static_cast<const float*>(kl->buffer) : nullptr;

        for (int i = 0; i < total_anchors; ++i) {
            if (scores[i] < confThresh) continue;

            // FIX: Correct anchor-center calculation.
            // Each grid cell has NUM_ANCHORS entries; i/NUM_ANCHORS gives the cell index.
            const int cell = i / NUM_ANCHORS;
            const float cx = (cell % grid_w + 0.5f) * h.stride;
            const float cy = (cell / grid_w + 0.5f) * h.stride;

            // ltrb offsets (in stride units) → absolute pixels
            const float x1 = cx - bboxes[i * 4 + 0] * h.stride;
            const float y1 = cy - bboxes[i * 4 + 1] * h.stride;
            const float x2 = cx + bboxes[i * 4 + 2] * h.stride;
            const float y2 = cy + bboxes[i * 4 + 3] * h.stride;
            const float w  = x2 - x1;
            const float hh = y2 - y1;
            if (w <= 0.f || hh <= 0.f) continue;

            NvDsInferParseObjectInfo obj{};
            obj.classId             = 0;
            obj.detectionConfidence = scores[i];
            obj.left   = clamp(x1, 0.f, netW - 1.f);
            obj.top    = clamp(y1, 0.f, netH - 1.f);
            obj.width  = clamp(w,  1.f, netW - obj.left);
            obj.height = clamp(hh, 1.f, netH - obj.top);

            // Landmarks: 5 points × (dx, dy) offsets from anchor center.
            // DS8's NvDsInferObjectDetectionInfo has no 'reserved' field, so we
            // push landmarks into the global LandmarkStore keyed on this bbox.
            // The SGIE src-pad probe fetches them via LandmarkStore::fetch().
            if (kpss) {
                float lm[10];
                for (int n = 0; n < 5; ++n) {
                    lm[n * 2 + 0] = clamp(cx + kpss[i * 10 + n * 2 + 0] * h.stride,
                                          0.f, netW - 1.f);
                    lm[n * 2 + 1] = clamp(cy + kpss[i * 10 + n * 2 + 1] * h.stride,
                                          0.f, netH - 1.f);
                }
                LandmarkStore::store(obj.left, obj.top, obj.width, obj.height, lm);
            }

            candidates.push_back(obj);
        }
    }

    // FIX: was "objectList = candidates" (no NMS!) — now apply greedy NMS
    objectList = greedyNMS(candidates, 0.4f);
    return true;
}
