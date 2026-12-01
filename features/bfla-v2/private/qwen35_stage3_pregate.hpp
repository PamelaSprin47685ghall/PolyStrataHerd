#pragma once

#include "stage3_pregate_boundary.hpp"
#include <qwen35.hpp>

namespace herd::bfla_v2::stage3::pregate {
// Pin admitted read route using actual Qwen35 fields. Caller still handles
// explicit prompt scope, single owner, expert placement and stream fencing.
Call native_call(strata::poly::Qwen35&, strata::poly::Qwen35::Block&,
                 int layer,std::int64_t absolute_begin,int rows,std::int64_t sample);
}
