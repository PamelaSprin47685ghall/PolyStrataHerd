#include "yarn_rows_device.cuh"

namespace herd::yarn {
#if defined(__CUDACC__) && !defined(__HIPCC__)
using Stream = cudaStream_t;
#else
using Stream = hipStream_t;
#endif

void rotate_rows(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                 int n_rot, float theta_scale, int rows, float eps, void* stream,
                 const strata::poly::RopeYarn& yarn, const long long* turns) {
    if (rows <= 0) return;
    detail::batched_rope<false><<<dim3(heads, 1, rows), dim >= 256 ? 256 : 128, 0,
        static_cast<Stream>(stream)>>>(x, x_stride, w, y, dim, heads, n_rot, theta_scale, eps, turns, yarn);
}

void rotate_axes(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                 int n_rot, float theta_scale, int rows, float eps, void* stream,
                 const strata::poly::RopeYarn& yarn, const int* axes, int sections) {
    if (rows <= 0) return;
    detail::batched_rope<true><<<dim3(heads, 1, rows), dim >= 256 ? 256 : 128, 0,
        static_cast<Stream>(stream)>>>(x, x_stride, w, y, dim, heads, n_rot, theta_scale, eps,
                                     nullptr, yarn, axes, sections);
}
}
