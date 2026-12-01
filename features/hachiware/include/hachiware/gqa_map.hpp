#ifndef HERD_HACHIWARE_GQA_MAP_HPP
#define HERD_HACHIWARE_GQA_MAP_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace herd::hachiware {

// Caller-supplied GQA mapping from every query head to its physical KV head.
// The oracle never invents a model's head geometry; the caller passes the
// actual mapping and this validates that it is balanced.
struct GqaMap {
    std::size_t query_heads;
    std::size_t kv_heads;
    std::vector<std::uint32_t> q_to_kv; // size == query_heads, each in [0, kv_heads)
};

// Balanced GQA: query_heads is a positive multiple of kv_heads, and every
// kv_head is shared by exactly query_heads / kv_heads query heads. Returns
// false for any out-of-range or unbalanced mapping.
inline bool validate_gqa(const GqaMap& map) {
    if (map.query_heads == 0 || map.kv_heads == 0 ||
        map.query_heads % map.kv_heads != 0 ||
        map.q_to_kv.size() != map.query_heads)
        return false;
    const auto per = map.query_heads / map.kv_heads;
    for (std::size_t kv = 0; kv < map.kv_heads; ++kv) {
        std::size_t count = 0;
        for (const auto value : map.q_to_kv) {
            if (value >= map.kv_heads) return false;
            if (value == kv) ++count;
        }
        if (count != per) return false;
    }
    return true;
}

// All query heads mapped to one physical KV head, in ascending query order.
// Returns an empty vector when the map is invalid or kv_head is out of range.
inline std::vector<std::uint32_t> query_heads_for(const GqaMap& map,
                                                  std::uint32_t kv_head) {
    std::vector<std::uint32_t> heads;
    if (!validate_gqa(map) || kv_head >= map.kv_heads) return heads;
    for (std::uint32_t q = 0; q < map.query_heads; ++q)
        if (map.q_to_kv[q] == kv_head) heads.push_back(q);
    return heads;
}

} // namespace herd::hachiware
#endif
