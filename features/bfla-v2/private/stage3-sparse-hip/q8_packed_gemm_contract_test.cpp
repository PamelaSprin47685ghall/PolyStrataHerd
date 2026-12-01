#include "q8_packed_gemm_contract.hpp"
#include <cassert>

int main() {
    using namespace herd::bfla_v2::stage3::packed_gemm;
    assert(verify_plan(full,false) && verify_plan(kept,true));
    auto wrong=kept;
    wrong.absolute[128]=128;
    assert(!verify_plan(wrong,true));
    wrong=full;
    ++wrong.causal_exclusive[16];
    assert(!verify_plan(wrong,false));
    assert(full.active_score_cells==918528 && kept.active_score_cells==656384);
    assert(checked_q8_half_input(1,0x7bff)==65504.f && can_round_half(65504.f));
    assert(!can_round_half(65505.f) && !can_round_half(-std::numeric_limits<float>::infinity()));
    try { (void)checked_q8_half_input(2,0x7bff); assert(false); }
    catch (const std::overflow_error&) {}
    for (auto bad:{0x7c00,0x7e00,0x8000}) {
        try { (void)checked_q8_half_input(1,bad); assert(false); }
        catch (const std::invalid_argument&) {}
    }
    try { (void)checked_q8_half_input(-128,0x3c00); assert(false); }
    catch (const std::invalid_argument&) {}
}
