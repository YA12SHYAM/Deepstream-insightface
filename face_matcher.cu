#include "face_matcher.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cuda_runtime.h>
#include <math.h>

#define EMB_SIZE 512
#define MATCH_THRESHOLD 0.45f // Adjust based on your model's accuracy

// Device (GPU) pointers
float* d_database_embeddings = nullptr;
float* d_query_embedding = nullptr;
float* d_scores = nullptr;

// Host (CPU) data
int num_known_faces = 0;
std::vector<std::string> known_names;

// CUDA Kernel: Calculates Cosine Similarity in parallel
__global__ void cosine_similarity_kernel(const float* query, const float* db, float* scores, int num_faces) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_faces) {
        float dot = 0.0f, q_norm = 0.0f, d_norm = 0.0f;
        for(int i = 0; i < EMB_SIZE; i++) {
            float q = query[i];
            float d = db[idx * EMB_SIZE + i];
            dot += q * d;
            q_norm += q * q;
            d_norm += d * d;
        }
        if (q_norm > 0.0f && d_norm > 0.0f) {
            scores[idx] = dot / (sqrtf(q_norm) * sqrtf(d_norm));
        } else {
            scores[idx] = 0.0f;
        }
    }
}

void init_face_database(const char* bin_file_path) {
    std::ifstream file(bin_file_path, std::ios::binary);
    if (!file) {
        std::cerr << "[GPU Matcher] ERROR: Could not open " << bin_file_path << std::endl;
        return;
    }

    // 1. Read total number of faces
    file.read(reinterpret_cast<char*>(&num_known_faces), sizeof(int));
    
    // 2. Allocate CPU memory for all embeddings
    size_t float_count = num_known_faces * EMB_SIZE;
    float* h_db = new float[float_count];

    // 3. Read Interleaved Data: [Name (32 bytes)] + [Embedding (2048 bytes)]
    for (int i = 0; i < num_known_faces; i++) {
        char name_buf[32];
        
        // Read the 32-byte name
        file.read(name_buf, 32);
        
        // Ensure null-termination just in case
        name_buf[31] = '\0'; 
        known_names.push_back(std::string(name_buf));

        // Read the 512 floats (2048 bytes) for this specific face
        // We place it directly into the correct offset in the h_db array
        file.read(reinterpret_cast<char*>(&h_db[i * EMB_SIZE]), EMB_SIZE * sizeof(float));
    }

    file.close();

    // 4. Allocate VRAM
    cudaMalloc((void**)&d_database_embeddings, float_count * sizeof(float));
    cudaMalloc((void**)&d_query_embedding, EMB_SIZE * sizeof(float));
    cudaMalloc((void**)&d_scores, num_known_faces * sizeof(float));
    
    // 5. Push embeddings to VRAM
    cudaMemcpy(d_database_embeddings, h_db, float_count * sizeof(float), cudaMemcpyHostToDevice);
    
    delete[] h_db;
    
    // Debug print to confirm clean data
    if (num_known_faces > 0) {
        std::cout << "[GPU Matcher] Loaded! First entry: " << known_names[0] << std::endl;
    }
}

std::string recognize_face_gpu(float* query_embedding_host) {
    if (num_known_faces == 0 || !d_query_embedding) return "Unknown";

    // Push the incoming live face embedding to VRAM
    cudaMemcpy(d_query_embedding, query_embedding_host, EMB_SIZE * sizeof(float), cudaMemcpyHostToDevice);

    // Launch Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_known_faces + threadsPerBlock - 1) / threadsPerBlock;
    cosine_similarity_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_query_embedding, d_database_embeddings, d_scores, num_known_faces);
    
    // Wait for GPU
    cudaDeviceSynchronize(); 

    // Pull scores back to CPU to find the best match
    float* h_scores = new float[num_known_faces];
    cudaMemcpy(h_scores, d_scores, num_known_faces * sizeof(float), cudaMemcpyDeviceToHost);

    float best_score = -1.0f;
    int best_match_idx = -1;
    
    for (int i = 0; i < num_known_faces; i++) {
        if (h_scores[i] > best_score) {
            best_score = h_scores[i];
            best_match_idx = i;
        }
    }
    delete[] h_scores;

    // NO THRESHOLD: Always print the highest match and its exact score!
    if (best_match_idx >= 0) {
        char result[64];
        snprintf(result, sizeof(result), "%s (%.2f)", known_names[best_match_idx].c_str(), best_score);
        return std::string(result);
    } 
    
    return "Database Error";
}

void cleanup_face_database() {
    if (d_database_embeddings) cudaFree(d_database_embeddings);
    if (d_query_embedding) cudaFree(d_query_embedding);
    if (d_scores) cudaFree(d_scores);
}
