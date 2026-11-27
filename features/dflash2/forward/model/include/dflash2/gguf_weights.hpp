#pragma once

#include <dflash2/model.hpp>

namespace herd::dflash2 {

class Loader;

// Assemble the CPU reference model's F32 parameters from a real DFlash2
// checkpoint. Only the six required layers and the two global norms are read;
// quantized matrices stay in the checkpoint for GgufMatrixProvider.
//
// Every F32 tensor is validated against its declared shape and byte count
// before it is copied, and every copied value must be finite. A missing or
// malformed tensor throws std::invalid_argument; a short payload throws
// std::runtime_error. The Loader must outlive this call, not the returned
// values: ModelWeights owns its data.
//
// ctx is set to zero (no zero-shot context rows); the caller supplies target
// features for whatever context it has. `layers` is always six entries.
ModelWeights assemble_model_weights(const Loader& checkpoint);

} // namespace herd::dflash2
