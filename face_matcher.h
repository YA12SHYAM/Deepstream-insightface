#ifndef FACE_MATCHER_H
#define FACE_MATCHER_H

#include <string>

// Load the binary file and push embeddings to VRAM
void init_face_database(const char* bin_file_path);

// Run the CUDA dot-product kernel and return the best match
std::string recognize_face_gpu(float* query_embedding_host);

// Free GPU memory on exit
void cleanup_face_database();

#endif
