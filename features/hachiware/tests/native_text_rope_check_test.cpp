#include "../private/native_text_rope_check.hpp"
#include <limits>
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s = herd::hachiware::sage;

int main() {
    const s::NativeTextRopeProfile p{64,89,89,false,false,false,false};
    s::KvRow row{};
    const auto make=[&](double angle) {
        row.normalized_pre_rope_k.fill(0.25f);
        row.native_post_rope_k=row.normalized_pre_rope_k;
        for(std::size_t head=0; head<s::kv_heads; ++head) {
            const auto base=head*s::channels, mate=base+32;
            const double a=1.125+head, b=-0.75;
            row.normalized_pre_rope_k[base]=static_cast<float>(a);
            row.normalized_pre_rope_k[mate]=static_cast<float>(b);
            row.native_post_rope_k[base]=static_cast<float>(a*std::cos(angle)-b*std::sin(angle));
            row.native_post_rope_k[mate]=static_cast<float>(a*std::sin(angle)+b*std::cos(angle));
        }
    };
    make(89);
    auto result=s::check_native_text_rope(row,p);
    CHECK(result.passed() && result.checked_pairs==2 && result.informative_pairs==2);
    make(90); // Equal norms do not prove the angle, even off by exactly one token.
    CHECK(s::check_native_text_rope(row,p).status==s::NativeTextRopeStatus::pair_mismatch);
    make(-89); // Wrong handedness also keeps the norm.
    CHECK(!s::check_native_text_rope(row,p).passed());
    make(0); // Raw/unrotated K is not a rotation receipt.
    CHECK(!s::check_native_text_rope(row,p).passed());
    make(89);
    row.native_post_rope_k[64]=std::nextafter(row.native_post_rope_k[64],1.f);
    CHECK(s::check_native_text_rope(row,p).status==s::NativeTextRopeStatus::tail_mismatch);
    make(89);
    row.native_post_rope_k[32]=std::numeric_limits<float>::quiet_NaN();
    CHECK(!s::check_native_text_rope(row,p).passed());
    make(89);
    auto bad=p;
    for (auto member : {&s::NativeTextRopeProfile::axes,&s::NativeTextRopeProfile::freq,
                         &s::NativeTextRopeProfile::yarn,&s::NativeTextRopeProfile::recorded}) {
        bad=p; bad.*member=true;
        CHECK(!s::check_native_text_rope(row,bad).passed());
    }
    bad=p; bad.text_turn=88;
    CHECK(!s::check_native_text_rope(row,bad).passed());
    for (int n : {0,63,256,258,-2}) {
        bad=p; bad.n_rot=n;
        CHECK(!s::check_native_text_rope(row,bad).passed());
    }
    bad=p; bad.absolute_pos=bad.text_turn=0;
    CHECK(!s::check_native_text_rope(row,bad).passed());
    const auto zero=s::check_native_text_rope(s::KvRow{},p);
    CHECK(zero.passed() && zero.informative_pairs==0);  // Caller must reject as an overall witness.
}
