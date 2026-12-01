#include "projected_input_capture.hpp"

#include <algorithm>
#include <functional>
#include <iostream>
#include <limits>

namespace p=herd::leapquant::sage::probe::projection;
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while(false)
template<class F> void rejects(F f) {
    try { f(); } catch(const std::logic_error&) { return; }
    catch(const std::runtime_error&) { return; }
    throw std::logic_error("expected rejection");
}

int main() try {
    p::Origin origin{61,13,7,9,231,0,6};
    std::array<std::vector<float>,8> native;
    p::Resident ptrs{};
    for (std::size_t i=0;i<native.size();++i) {
        native[i].resize(p::extents[i]);
        ptrs[i]=native[i].data();
    }
    std::vector<float> stage(p::packed_floats);
    auto sample=p::extents[0]+p::extents[1];
    std::vector<std::function<void()>> stream;
    auto copy=[&](p::Region region) {
        stream.push_back([&,region] {
            REQUIRE(region.floats==p::extents[static_cast<unsigned>(region.field)]);
            std::copy_n(region.data,region.floats,stage.data()+p::offset(static_cast<unsigned>(region.field)));
        });
    };
    int gdn=0, conv=0;
    auto eval=[&](p::Capture& c,int layers=30) {
        for (int i=0;i<layers;++i) {
            p::Call call{7,9,static_cast<std::uint32_t>(i+i/3),0,57};
            c.gdn(call,[&] {
                ++gdn;
                stream.push_back([&,call] {
                    if (call.layer==6 || call.layer==8)
                        for (unsigned k=0;k<native.size();++k)
                            std::fill(native[k].begin(),native[k].end(),float(10*k+call.layer));
                    if (call.layer==6) native[2][1]=-0.0f;
                });
                c.conv(call,ptrs,copy,[&] {
                    ++conv;
                    if (call.layer==6)
                        stream.push_back([&] { native[2][0]=999.f; native[3][0]=998.f; });
                });
            });
        }
    };
    p::Capture c(origin);
    c.begin(0);
    eval(c);
    REQUIRE(gdn==30 && conv==30 && stage[sample]==0.f); // no publication before fence
    const auto snap=c.finish(57,stage.data(),stage.size(),[&]{
        for (auto& work : stream) work();
    });
    REQUIRE(snap->origin.layer==6 && snap->origin.capture_serial==231 && snap->observed_convolution.layer==6 &&
            snap->observed_convolution.stream==9 && snap->accepted_end==57 && snap->native_gdn_calls==30);
    REQUIRE(std::signbit(snap->packed[p::offset(2)+1]));
    for (unsigned k=0;k<native.size();++k) {
        REQUIRE(snap->packed[p::offset(k)]==float(10*k+6));
        REQUIRE(snap->packed[p::offset(k)+p::extents[k]-1]==float(10*k+6));
        REQUIRE(native[k][0]==float(10*k+8)); // same scratch now holds a distinct layer
    }
    rejects([&] { (void)c.finish(57,stage.data(),stage.size(),[]{}); });

    p::Capture missing(origin); missing.begin(0);
    rejects([&] { missing.gdn({7,9,0,0,57},[]{}); });
    p::Capture wrong(origin); wrong.begin(0);
    rejects([&] {
        wrong.gdn({7,9,0,0,57},[&] {
            wrong.conv({7,8,0,0,57},ptrs,copy,[]{});
        });
    });
    p::Capture duplicate(origin); duplicate.begin(0);
    rejects([&] {
        duplicate.gdn({7,9,0,0,57},[&] {
            duplicate.conv({7,9,0,0,57},ptrs,copy,[]{});
            duplicate.conv({7,9,0,0,57},ptrs,copy,[]{});
        });
    });
    p::Capture incomplete(origin); incomplete.begin(0);
    eval(incomplete,29);
    rejects([&] { (void)incomplete.finish(57,stage.data(),stage.size(),[]{}); });
    p::Capture failed(origin); failed.begin(0); eval(failed);
    rejects([&] { (void)failed.finish(57,stage.data(),stage.size(),[]{
        throw std::runtime_error("mock fence failure");
    }); });
    rejects([&] { (void)failed.finish(57,stage.data(),stage.size(),[]{}); });
    p::Capture nan(origin); nan.begin(0); eval(nan);
    rejects([&] { (void)nan.finish(57,stage.data(),stage.size(),[&]{
        for (auto& work : stream) work();
        stage[sample]=std::numeric_limits<float>::quiet_NaN();
    }); });
    std::cout << "PASS projected capture: copy before mutation/reuse, stamped p57, fail-closed negatives\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
