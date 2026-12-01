#include "long_g64_key_order_fixture.hpp"
#include <iostream>
#include <vector>

namespace g = herd::kv::long_g64;
namespace f = g::key_order_fixture;
namespace k = herd::kv;
using k::Status;

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

static int parity(unsigned x) {
    int sign = 1;
    while (x) { sign = -sign; x &= x - 1; }
    return sign;
}

int main() {
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> plan;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout) == Status::ok);
    CHECK(g::TiledRead::make(2,SIZE_MAX,plan) == Status::ok);
    k::SequenceLedger ledger({4,9,0}, 2, layout->rows());
    k::Lease l{};
    CHECK(ledger.reserve(ledger.epoch(),f::rows,l) == Status::ok);
    CHECK(ledger.validate(l,f::rows) == Status::ok);
    CHECK(ledger.commit(l,f::rows) == Status::ok);
    std::array<std::array<g::TiledVector,f::rows>,2> keys{};
    std::vector<float> ws(plan->workspace_floats());
    g::TiledVector out{};
    for (unsigned h=0;h<2;++h) {
        for (std::size_t row=0;row<f::rows;++row) {
            const auto packed = f::packed_key(h,row);
            for (unsigned c=0;c<16;++c) {
                int sum=0;
                for (unsigned lane=0;lane<16;++lane) {
                    const auto n = (packed[lane/2] >> (4*(lane%2))) & 15;
                    sum += parity(c&lane) * (n < 8 ? n : n - 16);
                }
                keys[h][row][c] = sum / 4.f;
                CHECK(keys[h][row][c] == (c == h ? 4.f*f::amplitudes[h][row] : 0.f));
            }
        }
        bool swap = false;
        unsigned tiles = 0;
        const auto load = [&](const g::ReadTile& t,float* kk,float* vv) {
            if (t.kv_head != h || t.rows.first != 2u*tiles++) return Status::stale;
            for (std::size_t j=0;j<t.rows.count;++j) {
                const auto r = t.rows.first+j, vr = swap && r<2 ? 1-r : r;
                std::copy(keys[h][r].begin(),keys[h][r].end(),kk+j*g::Layout::channels);
                for (std::size_t c=0;c<g::Layout::channels;++c)
                    vv[j*g::Layout::channels+c] = static_cast<float>(f::expected_value(h,vr,c));
            }
            return Status::ok;
        };
        const auto run = [&] { return plan->attend(*layout,ledger,ledger.seq(),ledger.epoch(),
            f::layer,7+h,2,f::query(),ws.data(),ws.size(),out,load); };
        CHECK(run() == Status::ok && tiles == 2);
        for (std::size_t c=0;c<out.size();++c)
            CHECK(out[c] == static_cast<float>(f::expected_result(h,3,c)));
        swap = true; tiles = 0;
        // The tiles are still finite and well shaped after the wrong
        // association; the independent oracle, not a NaN check, detects it.
        CHECK(run() == Status::ok && tiles == 2);
        CHECK(std::fabs(out[0]-f::expected_result(h,3,0)) > 1.);
        CHECK(out[0] == static_cast<float>(f::expected_result(h,3,0,true)));
    }
    return 0;
}
