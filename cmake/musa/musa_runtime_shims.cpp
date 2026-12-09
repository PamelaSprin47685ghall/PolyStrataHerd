#include <cstddef>

extern "C" int musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* func, int blockSize, std::size_t dynamicSMemSize, unsigned int flags);

extern "C" int musaOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* func, int blockSize, std::size_t dynamicSMemSize) {
    return musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, func, blockSize, dynamicSMemSize, 0u);
}
