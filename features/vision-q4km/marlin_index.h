#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

struct MarlinEntry {
    int k, n, kp, np;
    uint64_t weights, weights_bytes, scales, scales_bytes;
};
struct MarlinIndex {
    std::string payload;
    std::map<std::string, MarlinEntry> matrices;
    std::set<std::string> retained;
    bool open(const std::string& directory, const std::string& source, std::string& error);
    bool read(uint64_t offset, uint64_t size, std::vector<unsigned char>& output, std::string& error) const;
};
int marlin_cuda(const void*, const void*, void*, void*, int, int, int, void*, int, int, cudaStream_t, int, int, int, int, unsigned*);
