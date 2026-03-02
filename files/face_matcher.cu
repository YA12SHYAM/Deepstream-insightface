#include "face_matcher.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cuda_runtime.h>
#include <math.h>

#define EMB_SIZE 512
#define MATCH_THRESHOLD 0.45f

// Device (GPU) pointers
static float* d_database_embeddings = nullptr;
static float* d_query_embedding     = nullptr;
static float* d_scores              = nullptr;

// Host (CPU) data
static int num_known_faces = 0;
static std::vector<std::string> known_names;

// ── CUDA helper macro ────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "[CUDA] " << cudaGetErrorString(err)                   \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
        }                                                                       \
    } while (0)

// ── Kernel ───────────────────────────────────────────────────────────────────
__global__ void cosine_similarity_kernel(
    const float* __restrict__ query,
    const float* __restrict__ db,
    float*                    scores,
    int                       num_faces)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_faces) return;

    float dot = 0.f, q_norm = 0.f, d_norm = 0.f;
    for (int i = 0; i < EMB_SIZE; ++i) {
        float q = query[i];
        float d = db[idx * EMB_SIZE + i];
        dot    += q * d;
        q_norm += q * q;
        d_norm += d * d;
    }
    scores[idx] = (q_norm > 0.f && d_norm > 0.f)
                  ? dot / (sqrtf(q_norm) * sqrtf(d_norm))
                  : 0.f;
}

// ── Public API ────────────────────────────────────────────────────────────────
void init_face_database(const char* bin_file_path) {
    std::ifstream file(bin_file_path, std::ios::binary);
    if (!file) {
        std::cerr << "[GPU Matcher] ERROR: Cannot open " << bin_file_path << std::endl;
        return;
    }

    file.read(reinterpret_cast<char*>(&num_known_faces), sizeof(int));
    if (num_known_faces <= 0) {
        std::cerr << "[GPU Matcher] ERROR: Database reports 0 faces." << std::endl;
        return;
    }

    // Read fixed-width 32-byte name strings
    for (int i = 0; i < num_known_faces; ++i) {
        char name_buf[32] = {};
        file.read(name_buf, 32);
        known_names.emplace_back(name_buf);
    }

    size_t float_count = (size_t)num_known_faces * EMB_SIZE;
    std::vector<float> h_db(float_count);
    file.read(reinterpret_cast<char*>(h_db.data()), float_count * sizeof(float));
    file.close();

    CUDA_CHECK(cudaMalloc(&d_database_embeddings, float_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_query_embedding,     EMB_SIZE     * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores,              num_known_faces * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_database_embeddings, h_db.data(),
                          float_count * sizeof(float), cudaMemcpyHostToDevice));

    std::cout << "[GPU Matcher] Loaded " << num_known_faces
              << " identities into VRAM." << std::endl;
}

std::string recognize_face_gpu(float* query_embedding_host) {
    if (num_known_faces == 0 || !d_query_embedding)
        return "Unknown (DB not loaded)";

    // FIX: was 'static float temp_emb[512]' — a shared buffer that could be
    // clobbered by concurrent calls. The host pointer passed in is always valid;
    // just use it directly.
    CUDA_CHECK(cudaMemcpy(d_query_embedding, query_embedding_host,
                          EMB_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    int threadsPerBlock = 256;
    int blocksPerGrid   = (num_known_faces + threadsPerBlock - 1) / threadsPerBlock;
    cosine_similarity_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_query_embedding, d_database_embeddings, d_scores, num_known_faces);

    CUDA_CHECK(cudaDeviceSynchronize());

    // FIX: use a local vector instead of a naked new[]/delete[] pair
    std::vector<float> h_scores(num_known_faces);
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores,
                          num_known_faces * sizeof(float), cudaMemcpyDeviceToHost));

    float best_score = -1.f;
    int   best_idx   = -1;
    for (int i = 0; i < num_known_faces; ++i) {
        if (h_scores[i] > best_score) {
            best_score = h_scores[i];
            best_idx   = i;
        }
    }

    char result[128];
    if (best_score >= MATCH_THRESHOLD && best_idx >= 0) {
        snprintf(result, sizeof(result), "%s (%.2f)",
                 known_names[best_idx].c_str(), best_score);
    } else if (best_idx >= 0) {
        snprintf(result, sizeof(result), "Unknown (closest: %s @ %.2f)",
                 known_names[best_idx].c_str(), best_score);
    } else {
        snprintf(result, sizeof(result), "Unknown (empty DB)");
    }
    return std::string(result);
}

void cleanup_face_database() {
    if (d_database_embeddings) { cudaFree(d_database_embeddings); d_database_embeddings = nullptr; }
    if (d_query_embedding)     { cudaFree(d_query_embedding);     d_query_embedding     = nullptr; }
    if (d_scores)              { cudaFree(d_scores);              d_scores              = nullptr; }
}
