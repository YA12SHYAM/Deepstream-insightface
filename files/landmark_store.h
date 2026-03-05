#ifndef LANDMARK_STORE_H
#define LANDMARK_STORE_H

// landmark_store.h
// Thread-safe global side-table that carries 5-point landmarks from the
// SCRFD custom parser into the SGIE src-pad probe, keyed on a bbox hash.
//
// Key  = integer-quantised (left, top, width, height) packed into uint64_t.
// Value = float[10]  —  {lx0,ly0, lx1,ly1, ... lx4,ly4}
//
// The parser writes on the nvinfer thread; the probe reads on the streaming
// thread shortly after.  A simple std::mutex is sufficient.

#include <array>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace LandmarkStore {

using Landmarks = std::array<float, 10>;

// Pack bbox into a 64-bit key (1-pixel resolution is fine for matching).
inline uint64_t make_key(float left, float top, float width, float height) {
    // Quantise to nearest integer pixel, pack into 16-bit fields.
    uint64_t l = static_cast<uint16_t>(static_cast<int>(left   + 0.5f));
    uint64_t t = static_cast<uint16_t>(static_cast<int>(top    + 0.5f));
    uint64_t w = static_cast<uint16_t>(static_cast<int>(width  + 0.5f));
    uint64_t h = static_cast<uint16_t>(static_cast<int>(height + 0.5f));
    return (l << 48) | (t << 32) | (w << 16) | h;
}

// Internal state — defined once in landmark_store.cpp
extern std::mutex                              g_mutex;
extern std::unordered_map<uint64_t, Landmarks> g_table;

// Called by the parser for every accepted detection.
inline void store(float left, float top, float width, float height,
                  const float kps[10])
{
    uint64_t key = make_key(left, top, width, height);
    Landmarks lm;
    for (int i = 0; i < 10; ++i) lm[i] = kps[i];
    std::lock_guard<std::mutex> lk(g_mutex);
    g_table[key] = lm;
}

// Called by the pipeline probe. Returns false if not found.
inline bool fetch(float left, float top, float width, float height,
                  Landmarks& out)
{
    uint64_t key = make_key(left, top, width, height);
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_table.find(key);
    if (it == g_table.end()) return false;
    out = it->second;
    g_table.erase(it);   // consume once — keeps the table bounded
    return true;
}

// Flush stale entries (call once per frame if desired).
inline void clear() {
    std::lock_guard<std::mutex> lk(g_mutex);
    g_table.clear();
}

} // namespace LandmarkStore

#endif // LANDMARK_STORE_H
