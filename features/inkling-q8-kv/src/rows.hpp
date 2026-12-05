#pragma once
#include "inkling2_kernels.hpp"

namespace herd::inkling_q8 {
void store_rows(const strata::poly::InkQkv&, const strata::poly::InkQkvRows&, int rows, void* stream);
void attend_rows(const strata::poly::InkAttn&, const strata::poly::InkAttnRows&, void* stream);
}
