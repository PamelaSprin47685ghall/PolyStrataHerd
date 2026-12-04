#pragma once

namespace strata::poly {
struct RopeYarn {
    float freq_scale{1.0f};
    float ext_factor{0.0f};
    float corr_low{0.0f};
    float corr_high{0.0f};
    float mscale{1.0f};
};
}

namespace herd::yarn {
// `turns` is device memory containing interleaved position/cache-row pairs.
void rotate_rows(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                 int n_rot, float theta_scale, int rows, float eps, void* stream,
                 const strata::poly::RopeYarn& yarn, const long long* turns);
}
