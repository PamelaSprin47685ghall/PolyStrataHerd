#include "bfla_v2/stage1_shadow.hpp"

#include <iostream>
#include <stdexcept>

using herd::bfla_v2::stage1::Phase;
using herd::bfla_v2::stage1::Shadow;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

template<class F> bool rejects(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

struct Fixture {
    int engine = 0, block = 0, position = 0, store_calls = 0, captures = 0;
    Shadow s{&engine, 129, 1};
    Shadow::Receipt advance(Phase phase, int n, int fault = 0) {
        return s.eval(&engine, phase, position, n, [&] {
            for (int l = 3; l <= 39; l += 4)
                s.attend(&engine, &block, l, position, n, [&] {
                    auto store = [&] { ++store_calls; };
                    auto capture = [&](float* dst, std::size_t len) {
                        ++captures;
                        if (fault == 1) throw std::runtime_error("failed copy fence");
                        for (std::size_t i = 0; i < len; ++i)
                            dst[i] = static_cast<float>((position + int(i / Shadow::key_width) + l +
                                              int(i % Shadow::key_width)) % 47 - 23) / 16;
                    };
                    if (fault != 3)
                        s.store(&engine, &block, position, n, store, capture);
                    if (fault == 2)
                        s.store(&engine, &block, position, n, store, capture);
                });
            position += n;
        }, [&] { return position - (fault == 4); });
    }
};

int main() {
    Fixture single, split;
    CHECK(single.advance(Phase::prompt, 128).full_blocks[0] == 1);
    CHECK(split.advance(Phase::prompt, 127).full_blocks[0] == 0);
    CHECK(split.advance(Phase::prompt, 1).full_blocks[0] == 1);
    CHECK(single.advance(Phase::prompt, 1).phase == Phase::prompt);
    CHECK(split.advance(Phase::prompt, 1).full_blocks[0] == 1);
    CHECK(single.advance(Phase::forced, 1).full_blocks[0] == 1);
    CHECK(split.advance(Phase::forced, 1).full_blocks[0] == 1);
    CHECK(single.store_calls == 30 && single.captures == 20);
    CHECK(split.store_calls == 40 && split.captures == 30);
    for (int l = 3; l <= 39; l += 4) {
        const auto a = single.s.blocks(l), b = split.s.blocks(l);
        CHECK(a.size() == 1 && b.size() == 1);
        CHECK(a[0].codes == b[0].codes && a[0].scale == b[0].scale);
        std::vector<double> features;
        for (int t = 0; t < Shadow::block_rows; ++t) {
            std::vector<double> row;
            for (int k = 0; k < Shadow::key_width; ++k)
                row.push_back(static_cast<double>((t + l + k) % 47 - 23) / 16);
            const auto f = herd::bfla_v2::index_reference::feature(row, 2, 256, 32, 1e-6);
            features.insert(features.end(), f.begin(), f.end());
        }
        const auto ref = herd::bfla_v2::index_reference::pool(features, 32);
        CHECK(a[0].codes == ref.codes && a[0].scale == ref.scale);
    }
    for (int fault = 1; fault <= 4; ++fault) {
        Fixture f;
        CHECK(rejects([&] { f.advance(Phase::prompt, 1, fault); }));
        CHECK(f.s.poisoned());
        CHECK(f.store_calls == (fault < 3 ? 1 : fault == 3 ? 0 : 10));
        CHECK(rejects([&] { f.s.blocks(3); }));
        CHECK(rejects([&] { f.advance(Phase::prompt, 1); }));
    }
    Fixture wrong_phase;
    CHECK(rejects([&] { wrong_phase.advance(Phase::forced, 1); }));
    CHECK(wrong_phase.store_calls == 0 && wrong_phase.captures == 0);
    return 0;
}
