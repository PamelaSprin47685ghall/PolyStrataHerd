#pragma once

#include <cstdint>

namespace herd::turbo3 {

// Q and output are [tokens, heads, dim]. Each K row has kv_heads*dim
// int8 codes followed by kv_heads*dim/32 FP16 scales; normally V is
// [key position, kv_heads, dim / 128, 50 bytes]. In diagnostic builds,
// q8_values selects the same Q8 row layout for V and skips inverse WHT.
// dim must be 256 and heads must be divisible by kv_heads. score provides
// chunk * heads * score_stride floats; score_stride is the cache capacity.
// The production Turbo3 path may use each row as split-K records of 258
// floats (max, sum, and 256 rotated value sums), reusing it across chunks;
// short contexts and Q8 diagnostics use the score/softmax/value path instead.
// When at is not
// null it points to a device-resident first position and max_keys bounds the
// cache; otherwise pos supplies the first position. The call is asynchronous.
void attend(const float* query, const void* keys, const void* values,
            float* output, int dim, int heads, int kv_heads, int64_t pos,
            int tokens, bool whole, const long long* at, int max_keys,
            float scale, void* stream, bool q8_values, float* score, int chunk, int score_stride);

// Chunk K/V contain key_count local rows beginning at global key_first.
// ml is [tokens, heads, 2] (running maximum, exponential sum). Between
// chunks out holds the unnormalized weighted sum in the V basis (original
// coordinates for q8_values, rotated otherwise). first initializes this state;
// last normalizes and, for Turbo3, inverse-rotates out.
// Chunks for the same state must be submitted in order on the same stream.
void attend_chunk(const float* q, const void* k, const void* v, float* out,
                  float* ml, int dim, int heads, int kv_heads, int64_t pos,
                  int tokens, bool whole, int64_t key_first, int key_count,
                  bool first, bool last, float scale, void* stream, bool q8_values = false);

}  // namespace herd::turbo3
