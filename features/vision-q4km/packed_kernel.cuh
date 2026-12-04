// Included in the upstream CUDA TU's private namespace.
struct PackedHalf {
    __device__ float operator()(uint16_t bits) const { return __half2float(__ushort_as_half(bits)); }
};

template<uint32_t Type>
__global__ void k_dequant_packed(const uint8_t* src, uint16_t* dst, size_t count) {
    constexpr int width = vision_q4km::block_values;
    constexpr int bytes = vision_q4km::block_bytes(Type);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < count; idx += (size_t) gridDim.x * blockDim.x)
        dst[idx] = f_to_f16bits(vision_q4km::value(src + (idx / width) * bytes, idx % width, Type, PackedHalf{}));
}
