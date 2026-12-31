#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M8-B2: Zero-dynamic-index 4-slot scalar carriers for dual-card B=4/8 multi-stream (1..4 seqs/card).
// Eliminates MTGPU backend lowering of 32-slot by-value SeqBatch/SeqConvBatch arrays into 248/254 VGPRs!
struct SeqBatch4 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    float* state0 = nullptr;
    float* state1 = nullptr;
    float* state2 = nullptr;
    float* state3 = nullptr;
    float* snap0 = nullptr;
    float* snap1 = nullptr;
    float* snap2 = nullptr;
    float* snap3 = nullptr;
};

struct SeqConvBatch4 {
    float* past0 = nullptr;
    float* past1 = nullptr;
    float* past2 = nullptr;
    float* past3 = nullptr;
    float* snap0 = nullptr;
    float* snap1 = nullptr;
    float* snap2 = nullptr;
    float* snap3 = nullptr;
};

__device__ __forceinline__ int seq4_first(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.first0;
        case 1: return b.first1;
        case 2: return b.first2;
        default: return b.first3;
    }
}

__device__ __forceinline__ int seq4_rows(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.rows0;
        case 1: return b.rows1;
        case 2: return b.rows2;
        default: return b.rows3;
    }
}

__device__ __forceinline__ float* seq4_state(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.state0;
        case 1: return b.state1;
        case 2: return b.state2;
        default: return b.state3;
    }
}

__device__ __forceinline__ float* seq4_snap(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.snap0;
        case 1: return b.snap1;
        case 2: return b.snap2;
        default: return b.snap3;
    }
}

__device__ __forceinline__ float* conv4_past(const SeqConvBatch4& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    float* p = (s == 0) ? b.past0 : b.past3;
    p = (s == 1) ? b.past1 : p;
    p = (s == 2) ? b.past2 : p;
    return p;
#else
    switch (s) {
        case 0: return b.past0;
        case 1: return b.past1;
        case 2: return b.past2;
        default: return b.past3;
    }
#endif
}

__device__ __forceinline__ float* conv4_snap(const SeqConvBatch4& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    float* p = (s == 0) ? b.snap0 : b.snap3;
    p = (s == 1) ? b.snap1 : p;
    p = (s == 2) ? b.snap2 : p;
    return p;
#else
    switch (s) {
        case 0: return b.snap0;
        case 1: return b.snap1;
        case 2: return b.snap2;
        default: return b.snap3;
    }
#endif
}

inline SeqBatch4 pack_seq_batch4(const SeqBatch& s) noexcept {
    SeqBatch4 out{};
    out.n = s.n;
    if (s.n > 0) { out.first0 = s.first[0]; out.rows0 = s.rows[0]; out.state0 = s.state[0]; out.snap0 = s.snap[0]; }
    if (s.n > 1) { out.first1 = s.first[1]; out.rows1 = s.rows[1]; out.state1 = s.state[1]; out.snap1 = s.snap[1]; }
    if (s.n > 2) { out.first2 = s.first[2]; out.rows2 = s.rows[2]; out.state2 = s.state[2]; out.snap2 = s.snap[2]; }
    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }
    return out;
}

inline SeqConvBatch4 pack_seq_conv_batch4(const SeqConvBatch& c, int n) noexcept {
    SeqConvBatch4 out{};
    if (n > 0) { out.past0 = c.past[0]; out.snap0 = c.snap[0]; }
    if (n > 1) { out.past1 = c.past[1]; out.snap1 = c.snap[1]; }
    if (n > 2) { out.past2 = c.past[2]; out.snap2 = c.snap[2]; }
    if (n > 3) { out.past3 = c.past[3]; out.snap3 = c.snap[3]; }
    return out;
}

// Wave M10-A2: Zero-dynamic-index 8-slot scalar carriers for B=8 No-Draft (5..8 seqs/card).
// Eliminates MTGPU backend lowering of 32-slot by-value SeqBatch/SeqConvBatch arrays into 248/254 VGPRs!
struct SeqBatch8 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int first4 = 0, first5 = 0, first6 = 0, first7 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    int rows4 = 0, rows5 = 0, rows6 = 0, rows7 = 0;
    float* state0 = nullptr; float* state1 = nullptr; float* state2 = nullptr; float* state3 = nullptr;
    float* state4 = nullptr; float* state5 = nullptr; float* state6 = nullptr; float* state7 = nullptr;
    float* snap0 = nullptr;  float* snap1 = nullptr;  float* snap2 = nullptr;  float* snap3 = nullptr;
    float* snap4 = nullptr;  float* snap5 = nullptr;  float* snap6 = nullptr;  float* snap7 = nullptr;
};

struct SeqConvBatch8 {
    float* past0 = nullptr; float* past1 = nullptr; float* past2 = nullptr; float* past3 = nullptr;
    float* past4 = nullptr; float* past5 = nullptr; float* past6 = nullptr; float* past7 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
    float* snap4 = nullptr; float* snap5 = nullptr; float* snap6 = nullptr; float* snap7 = nullptr;
};

__device__ __forceinline__ int seq8_first(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.first0; case 1: return b.first1; case 2: return b.first2; case 3: return b.first3;
        case 4: return b.first4; case 5: return b.first5; case 6: return b.first6; default: return b.first7;
    }
}

__device__ __forceinline__ int seq8_rows(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.rows0; case 1: return b.rows1; case 2: return b.rows2; case 3: return b.rows3;
        case 4: return b.rows4; case 5: return b.rows5; case 6: return b.rows6; default: return b.rows7;
    }
}

__device__ __forceinline__ float* seq8_state(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.state0; case 1: return b.state1; case 2: return b.state2; case 3: return b.state3;
        case 4: return b.state4; case 5: return b.state5; case 6: return b.state6; default: return b.state7;
    }
}

__device__ __forceinline__ float* seq8_snap(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
}

__device__ __forceinline__ float* conv8_past(const SeqConvBatch8& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    float* p = (s == 0) ? b.past0 : b.past7;
    p = (s == 1) ? b.past1 : p;
    p = (s == 2) ? b.past2 : p;
    p = (s == 3) ? b.past3 : p;
    p = (s == 4) ? b.past4 : p;
    p = (s == 5) ? b.past5 : p;
    p = (s == 6) ? b.past6 : p;
    return p;
#else
    switch (s) {
        case 0: return b.past0; case 1: return b.past1; case 2: return b.past2; case 3: return b.past3;
        case 4: return b.past4; case 5: return b.past5; case 6: return b.past6; default: return b.past7;
    }
#endif
}

__device__ __forceinline__ float* conv8_snap(const SeqConvBatch8& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    float* p = (s == 0) ? b.snap0 : b.snap7;
    p = (s == 1) ? b.snap1 : p;
    p = (s == 2) ? b.snap2 : p;
    p = (s == 3) ? b.snap3 : p;
    p = (s == 4) ? b.snap4 : p;
    p = (s == 5) ? b.snap5 : p;
    p = (s == 6) ? b.snap6 : p;
    return p;
#else
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
#endif
}

inline SeqBatch8 pack_seq_batch8(const SeqBatch& s) noexcept {
    SeqBatch8 out{};
    out.n = s.n;
    if (s.n > 0) { out.first0 = s.first[0]; out.rows0 = s.rows[0]; out.state0 = s.state[0]; out.snap0 = s.snap[0]; }
    if (s.n > 1) { out.first1 = s.first[1]; out.rows1 = s.rows[1]; out.state1 = s.state[1]; out.snap1 = s.snap[1]; }
    if (s.n > 2) { out.first2 = s.first[2]; out.rows2 = s.rows[2]; out.state2 = s.state[2]; out.snap2 = s.snap[2]; }
    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }
    if (s.n > 4) { out.first4 = s.first[4]; out.rows4 = s.rows[4]; out.state4 = s.state[4]; out.snap4 = s.snap[4]; }
    if (s.n > 5) { out.first5 = s.first[5]; out.rows5 = s.rows[5]; out.state5 = s.state[5]; out.snap5 = s.snap[5]; }
    if (s.n > 6) { out.first6 = s.first[6]; out.rows6 = s.rows[6]; out.state6 = s.state[6]; out.snap6 = s.snap[6]; }
    if (s.n > 7) { out.first7 = s.first[7]; out.rows7 = s.rows[7]; out.state7 = s.state[7]; out.snap7 = s.snap[7]; }
    return out;
}

#if defined(__MUSA_BUILD__)
// Wave X44: ranged variant for seqs.n > 8 chunked dispatch (base..base+count-1, count <= 8).
inline SeqBatch8 pack_seq_batch8_range(const SeqBatch& s, int base, int count) noexcept {
    SeqBatch8 out{};
    out.n = count;
    if (count > 0) { out.first0 = s.first[base + 0]; out.rows0 = s.rows[base + 0]; out.state0 = s.state[base + 0]; out.snap0 = s.snap[base + 0]; }
    if (count > 1) { out.first1 = s.first[base + 1]; out.rows1 = s.rows[base + 1]; out.state1 = s.state[base + 1]; out.snap1 = s.snap[base + 1]; }
    if (count > 2) { out.first2 = s.first[base + 2]; out.rows2 = s.rows[base + 2]; out.state2 = s.state[base + 2]; out.snap2 = s.snap[base + 2]; }
    if (count > 3) { out.first3 = s.first[base + 3]; out.rows3 = s.rows[base + 3]; out.state3 = s.state[base + 3]; out.snap3 = s.snap[base + 3]; }
    if (count > 4) { out.first4 = s.first[base + 4]; out.rows4 = s.rows[base + 4]; out.state4 = s.state[base + 4]; out.snap4 = s.snap[base + 4]; }
    if (count > 5) { out.first5 = s.first[base + 5]; out.rows5 = s.rows[base + 5]; out.state5 = s.state[base + 5]; out.snap5 = s.snap[base + 5]; }
    if (count > 6) { out.first6 = s.first[base + 6]; out.rows6 = s.rows[base + 6]; out.state6 = s.state[base + 6]; out.snap6 = s.snap[base + 6]; }
    if (count > 7) { out.first7 = s.first[base + 7]; out.rows7 = s.rows[base + 7]; out.state7 = s.state[base + 7]; out.snap7 = s.snap[base + 7]; }
    return out;
}
#endif

inline SeqConvBatch8 pack_seq_conv_batch8(const SeqConvBatch& c, int n) noexcept {
    SeqConvBatch8 out{};
    if (n > 0) { out.past0 = c.past[0]; out.snap0 = c.snap[0]; }
    if (n > 1) { out.past1 = c.past[1]; out.snap1 = c.snap[1]; }
    if (n > 2) { out.past2 = c.past[2]; out.snap2 = c.snap[2]; }
    if (n > 3) { out.past3 = c.past[3]; out.snap3 = c.snap[3]; }
    if (n > 4) { out.past4 = c.past[4]; out.snap4 = c.snap[4]; }
    if (n > 5) { out.past5 = c.past[5]; out.snap5 = c.snap[5]; }
    if (n > 6) { out.past6 = c.past[6]; out.snap6 = c.snap[6]; }
    if (n > 7) { out.past7 = c.past[7]; out.snap7 = c.snap[7]; }
    return out;
}
#endif
