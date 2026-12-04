// Included by grouped.hip after the shared routed-weight helpers.
template<> struct Weight<16> {
    using Block = block_iq2_xxs;
    static constexpr int lanes_per_block = 8, k = 256, waves = 1;
    int q[8], scale;
    float d;
    __device__ static Weight load(const Block& w, int part, const uint32_t* grid) {
        Weight r;
        const unsigned codes = word2(w.qs, 2 * part), aux = word2(w.qs, 2 * part + 1);
        r.scale = (aux >> 27) | 1;
        r.d = __half2float(w.d);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned signs = parity_signs(aux >> (7 * i));
            const unsigned index = 2 * ((codes >> (8 * i)) & 255);
            r.q[2 * i] = signed_grid(grid[index], signs & 15);
            r.q[2 * i + 1] = signed_grid(grid[index + 1], signs >> 4);
        }
        return r;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum = dot4(q[j], word4(x[part].qs, j), sum);
        return (d * __low2float(x[part].ds)) * (sum * scale / 8);
    }
};

template<int Type> struct Iq1Weight {
    using Block = std::conditional_t<Type == 19, block_iq1_s, block_iq1_m>;
    static constexpr int lanes_per_block = 8, k = 256, waves = 1;
    unsigned q[4];
    int scales;
    float d;
    unsigned signs;
    __device__ static Iq1Weight load(const Block& w, int part, const uint32_t* grid) {
        Iq1Weight r;
        const unsigned codes = word2(w.qs, part);
        if constexpr (Type == 19) {
            const unsigned h = w.qh[part];
            r.d = __half2float(w.d) * (((h >> 11) & 14) + 1);
            r.signs = h >> 15;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                r.q[i] = grid[((codes >> (8 * i)) & 255) | (((h >> (3 * i)) & 7) << 8)];
        } else {
            const unsigned h = unsigned(w.qh[2 * part]) | (unsigned(w.qh[2 * part + 1]) << 8);
            const unsigned a = word2(w.scales, 0), b = word2(w.scales, 1);
            r.d = __half2float(__ushort_as_half((a >> 12 & 15) | (a >> 24 & 0xf0) | (b >> 4 & 0xf00) | (b >> 16 & 0xf000)));
            r.scales = ((part < 4 ? a : b) >> (16 * ((part / 2) & 1) + 6 * (part & 1))) & 63;
            r.signs = h;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                r.q[i] = grid[((codes >> (8 * i)) & 255) | (((h >> (4 * i)) & 7) << 8)];
        }
        return r;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        const auto& a = x[part];
        int sum[2] = {};
        float correction[2] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = word4(a.qs, 2 * i), v = word4(a.qs, 2 * i + 1);
            constexpr bool mixed = Type == 29;
            const int half = mixed ? i / 2 : 0;
            sum[half] = dot4(q[i] & 0x0f0f0f0f, u, sum[half]);
            sum[half] = dot4((q[i] >> 4) & 0x0f0f0f0f, v, sum[half]);
            if constexpr (mixed) {
                const float delta = -1.0f + ((signs >> (4 * i)) & 8 ? -IQ1M_DELTA : IQ1M_DELTA);
                correction[half] += delta * dot4(v, 0x01010101, dot4(u, 0x01010101));
            }
        }
        if constexpr (Type == 19) {
            const float2 ds = __half22float2(a.ds);
            return d * (ds.x * sum[0] + ds.y * (-1.0f + (signs ? -IQ1S_DELTA : IQ1S_DELTA)));
        } else {
            return (d * __low2float(a.ds)) * ((sum[0] + correction[0]) * (2 * (scales & 7) + 1) +
                                             (sum[1] + correction[1]) * (2 * (scales >> 3) + 1));
        }
    }
};
template<> struct Weight<19> : Iq1Weight<19> {};
template<> struct Weight<29> : Iq1Weight<29> {};

template<> struct Weight<20> {
    using Block = block_iq4_nl;
    static constexpr int lanes_per_block = 2, k = 32, waves = 1;
    int2 q[2];
    float d;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        r.d = __half2float(w.d);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned codes = word2(w.qs, 2 * part + i);
            constexpr unsigned low0 = 0xbfad9881, low1 = 0xf6eaddcf;
            constexpr unsigned high0 = 0x26190d01, high1 = 0x71594535;
            const unsigned select = 0x32103210u | ((codes & 0x88888888u) >> 1);
            unsigned decoded[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned c = codes >> (16 * j);
                decoded[j] = __byte_perm(__byte_perm(low0, low1, c), __byte_perm(high0, high1, c), select >> (16 * j));
            }
            r.q[i] = make_int2(__byte_perm(decoded[0], decoded[1], 0x6420), __byte_perm(decoded[0], decoded[1], 0x7531));
        }
        return r;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sum = dot4(q[i].x, word4(x->qs, 2 * part + i), sum);
            sum = dot4(q[i].y, word4(x->qs, 2 * part + i + 4), sum);
        }
        return (d * __low2float(x->ds)) * sum;
    }
};

template<> struct Weight<42> {
    using Block = block_q2_0;
    static constexpr int lanes_per_block = 2, k = 64, waves = 1;
    int q[8];
    float d;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        r.d = __half2float(w.d);
        const auto* qs = reinterpret_cast<const uint16_t*>(w.qs) + 4 * part;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned packed = qs[i];
            const unsigned even = __byte_perm(0x020100ff, 0, packed & 0x3333);
            const unsigned odd = __byte_perm(0x020100ff, 0, (packed >> 2) & 0x3333);
            r.q[2 * i] = __byte_perm(even, odd, 0x5140);
            r.q[2 * i + 1] = __byte_perm(even, odd, 0x7362);
        }
        return r;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = dot4(q[i], word4(x[part].qs, i), sum);
        return (d * __low2float(x[part].ds)) * sum;
    }
};
