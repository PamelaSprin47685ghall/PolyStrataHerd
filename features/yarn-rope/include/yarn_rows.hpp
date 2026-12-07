#pragma once

#if defined(HERD_YARN_UPSTREAM_TYPES)
#include <strata/poly/kernels.hpp>
#else
namespace strata::poly {
struct RopeYarn {
    float freq_scale{1.0f};
    float ext_factor{0.0f};
    float corr_low{0.0f};
    float corr_high{0.0f};
    float mscale{1.0f};
};
}
#endif

namespace herd::yarn {
// Null unless the module registered the active YaRN seams. The config is immutable in service.
const strata::poly::RopeYarn* active_rows_config();

// `turns` is device memory containing interleaved position/cache-row pairs.
void rotate_rows(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                 int n_rot, float theta_scale, int rows, float eps, void* stream,
                 const strata::poly::RopeYarn& yarn, const long long* turns);
// Axes are three interleaved device coordinates per token, as in IMRoPE.
void rotate_axes(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                 int n_rot, float theta_scale, int rows, float eps, void* stream,
                 const strata::poly::RopeYarn& yarn, const int* axes, int sections);
}
