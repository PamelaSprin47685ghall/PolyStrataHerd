#pragma once
#include "leapquant/window.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace herd::leapquant::private_codec {
struct Record {
    std::vector<float> native;
    double max_abs=0;
    double l2=0;
    std::size_t factor_rank=0;
};

// Sage's native B.s is [head][value column][key row], while Boundary is
// [key row][value column]. B.past must not be passed to this converter.
inline Record pair_matrix_head(const float* native,std::size_t count,std::size_t dim,
                               std::size_t rank,bool smooth_rows) {
    if (!native || !dim || dim>256 || count!=dim*dim || rank>dim)
        throw std::invalid_argument("invalid detached B.s head extent");
    Vector row_major(count);
    for(std::size_t k=0;k<dim;++k)
        for(std::size_t v=0;v<dim;++v)
            row_major[k*dim+v]=native[v*dim+k];
    const auto codec=Boundary::encode(Matrix(dim,dim,std::move(row_major)),rank,smooth_rows);
    const auto matrix=codec.materialize();
    Record result{std::vector<float>(count),0,0,codec.left_factors().size()};
    for(std::size_t k=0;k<dim;++k) for(std::size_t v=0;v<dim;++v) {
        const auto ix=v*dim+k;
        const auto x=matrix.values()[k*dim+v];
        if (!std::isfinite(x) || std::abs(x)>std::numeric_limits<float>::max())
            throw std::domain_error("codec materialization outside finite f32");
        result.native[ix]=static_cast<float>(x);
        const auto e=std::abs(static_cast<double>(result.native[ix])-native[ix]);
        result.max_abs=std::max(result.max_abs,e);
        result.l2=std::hypot(result.l2,e);
    }
    return result;
}
} // namespace herd::leapquant::private_codec
