// landmark_store.cpp
// Provides storage for the two globals declared extern in landmark_store.h.
// Must be compiled into BOTH the parser .so AND the pipeline binary so each
// has its own instance — they communicate via the .so's exported symbols at
// runtime (the pipeline links against the parser .so).
//
// If you prefer a single shared instance, compile this file into a tiny
// shared lib and link both targets against it.

#include "landmark_store.h"

namespace LandmarkStore {
    std::mutex                               g_mutex;
    std::unordered_map<uint64_t, Landmarks>  g_table;
}
