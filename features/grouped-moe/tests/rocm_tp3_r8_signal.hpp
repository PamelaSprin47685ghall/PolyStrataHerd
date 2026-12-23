#pragma once

namespace tp3_signal {

#ifdef __HIPCC__
#define TP3_SIGNAL_HD __host__ __device__
#else
#define TP3_SIGNAL_HD
#endif

// Four disjoint exponent ranges. Keep all 40 * 256 * 2048 labels
// distinct in binary32. With x < 64 and scale < 13/512, x*x*512*scale
// is below 53248. The two positive shared terms together add < 2080.
TP3_SIGNAL_HD constexpr float down_scale(int expert, int layer, int column) {
    const int tag = 0x800000 + expert + 256 * layer + 10240 * (column & 511);
    return float(tag) * 0x1p-32f * float(1 << (column >> 9));
}

// The shared branch is already gated. Give it a non-repeating column
// signature even on a row with no local routed experts.
TP3_SIGNAL_HD constexpr float initial_fo(int rank, int i, int seed) {
    if (rank == 2) return 0.f;
    return float(32 + ((i % 2048 + 43 * (i / 2048) + 71 * seed + 311 * rank) & 2047)) * 0.5f;
}

TP3_SIGNAL_HD constexpr float weight(int slot, int seed) {
    // Opposite perturbations preserve the sum of all eight integer numerators.
    const int bias = 1 + (seed & 1023);
    return float(2048 * (slot + 1) + (slot % 2 ? bias : -bias)) / (2048 * 36);
}

TP3_SIGNAL_HD constexpr float inject(int i, int seed) {
    return float(((i * 19 + seed * 373) & 1023) - 512) * 0x1p-8f;
}

TP3_SIGNAL_HD constexpr float norm(int i, int seed) {
    return .25f + float((i * 29 + seed * 137) & 1023) * 0x1p-11f;
}

constexpr int seed(int request, int round, int j) {
    return 373 * request + 97 * round + 13 * j;
}

#undef TP3_SIGNAL_HD

} // namespace tp3_signal
