#include "native_saw_formal640_eval.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace herd::kv;
using namespace herd::kv::p1;
using Gate=NativeSawAllLayerSelection;
namespace g=herd::kv::long_g64;
#define CHECK(x) do { if (!(x)) {std::cerr<<__LINE__<<": "<<#x<<'\n';std::abort();} } while(false)

namespace {
struct Fixture {
    int engine{},stream{};
    NativeCaptureOwner owner{&engine,&stream,0};
    SeqKey seq{1,1,0};
    NativeSawCapture capture{owner,seq,1,NativeSawCapture::FormalSingle640{}};
    std::optional<g::Layout> layout;
    std::array<int,10> blocks{},weights{};
    std::array<float,Gate::q_cells> old{},candidate{};
    std::array<float,2048> output{};
    std::vector<float> k=std::vector<float>(128*NativeSawCapture::width);
    std::vector<float> v=std::vector<float>(128*NativeSawCapture::width);
    Fixture() { CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok); }
    void produce(int layer,std::uint64_t first,std::size_t n) {
        const auto count=n*NativeSawCapture::width;
        CHECK(capture.capture({owner,seq,layer,{first,n},k.data(),v.data(),NativeSawCapture::width,count,count},
          [](const auto&) noexcept {return NativeShadowEncodeReceipt{Status::ok,true};})==Status::ok);
    }
    void fill128(unsigned start) {
        CHECK(capture.begin(start,128)==Status::ok);
        for (int layer=3;layer<=39;layer+=4) produce(layer,start,128);
        CHECK(capture.publish({owner,seq,start+128,true})==Status::ok);
    }
    Gate::Binding link(unsigned i) const {
        return {&blocks[i],&weights[i],{old.data(),sizeof(old)},
            {candidate.data(),sizeof(candidate)},{output.data(),sizeof(output)}};
    }
};

void row(int native_layers) {
    Fixture f;
    f.fill128(0);
    Gate gate(f.capture,*f.layout,f.owner,f.seq,f.capture.ledger().epoch());
    CHECK(f.capture.begin(128,1)==Status::ok);
    for (int i=0;i<10;++i) {
        const auto layer=3+4*i;
        f.produce(layer,128,1);
        std::optional<Gate::Operation> lease,not_yet;
        CHECK(gate.stage(layer,f.link(i),lease)==Status::ok && lease);
        const bool stock=i<native_layers;
        const auto decision=gate.select(*lease,stock? Gate::Work::rejected_retired:Gate::Work::ready_retired,!stock);
        CHECK(decision.route==(stock?Gate::Route::native:Gate::Route::candidate));
        CHECK(decision.input==(stock?f.old.data():f.candidate.data()));
        if (i<9)
            CHECK(gate.stage(layer+4,f.link(i+1),not_yet)==Status::stale && !not_yet);
        CHECK(gate.retire_projection(*lease,true)==Status::ok);
    }
    CHECK(f.capture.publish({f.owner,f.seq,129,true})==Status::ok);
    const auto result=gate.finish({f.owner,f.seq,129,true});
    CHECK(result==(native_layers==0 ? Gate::Outcome::all_candidate :
                   native_layers==10 ? Gate::Outcome::all_stock : Gate::Outcome::mixed));
}


void integrated_proxy(unsigned mask, int failed_layer=-1) {
    using Eval=NativeSawFormal640Eval;
    Fixture f;
    f.fill128(0);
    Eval eval(f.capture,*f.layout,f.owner,f.seq,f.capture.ledger().epoch());
    CHECK(f.capture.begin(128,1)==Status::ok);
    unsigned state=1, expected=1, projected=0;
    std::uint64_t lease=0;
    std::optional<Gate::Operation> previous;
    for (int i=0;i<10;++i) {
        const auto layer=3+4*i;
        const bool takes_candidate=(mask&(1u<<i))!=0;
        // The next producer consumes the prior selected path's live state.
        f.k[0]=static_cast<float>(state);
        f.produce(layer,128,1);
        const auto status=eval.layer(layer,f.link(i),
            [&](const auto& op,const auto& view) noexcept {
                CHECK(f.capture.validate_layer_self_read(f.owner,*f.layout,view,layer)==Status::ok);
                CHECK(op.layer==layer && op.before.committed==128);
                CHECK(op.lease && (!lease || lease==op.lease));
                lease=op.lease;
                CHECK(f.k[0]==static_cast<float>(expected));
                f.old[0]=static_cast<float>(state*2);
                if (takes_candidate) f.candidate[0]=static_cast<float>(state*2+1);
                return Eval::GateReceipt{op,takes_candidate?Gate::Work::ready_retired:
                    Gate::Work::rejected_retired,takes_candidate};
            },
            [&](const auto& op,auto selected) noexcept {
                CHECK(selected.route==(takes_candidate?Gate::Route::candidate:Gate::Route::native));
                CHECK(selected.input==(takes_candidate?f.candidate.data():f.old.data()));
                ++projected;
                state=static_cast<unsigned>(selected.input[0]);
                if (i==failed_layer) { CHECK(previous); return Eval::ProjectionReceipt{*previous,true}; }
                previous=op;
                return Eval::ProjectionReceipt{op,true};
            });
        if (i==failed_layer) {
            CHECK(status==Status::poisoned && projected==static_cast<unsigned>(i+1));
            const auto terminal=eval.finish({f.owner,f.seq,129,true});
            CHECK(terminal.outcome==Gate::Outcome::terminal && terminal.candidate_mask==0);
            CHECK(f.capture.ledger().epoch().committed==128);
            return;
        }
        expected=expected*2+takes_candidate;
        CHECK(status==Status::ok && state==expected);
    }
    CHECK(projected==10 && f.capture.publish({f.owner,f.seq,129,true})==Status::ok);
    const auto summary=eval.finish({f.owner,f.seq,129,true});
    CHECK(summary.candidate_mask==mask);
    CHECK(summary.outcome==(mask==0 ? Gate::Outcome::all_stock :
                            mask==1023 ? Gate::Outcome::all_candidate : Gate::Outcome::mixed));
}

void terminal(bool before_projection) {
    Fixture f;
    f.fill128(0);
    Gate gate(f.capture,*f.layout,f.owner,f.seq,f.capture.ledger().epoch());
    CHECK(f.capture.begin(128,1)==Status::ok);
    f.produce(3,128,1);
    std::optional<Gate::Operation> lease,other;
    CHECK(gate.stage(3,f.link(0),lease)==Status::ok);
    const auto selected=gate.select(*lease,
        before_projection ? Gate::Work::unknown : Gate::Work::ready_retired,true);
    if (!before_projection) {
        CHECK(selected.route==Gate::Route::candidate);
        CHECK(gate.retire_projection(*lease,false)==Status::poisoned);
    } else CHECK(selected.route==Gate::Route::terminal && !selected.input);
    CHECK(gate.select(*lease,Gate::Work::rejected_retired,false).route==Gate::Route::terminal);
    CHECK(gate.stage(7,f.link(1),other)==Status::stale && !other);
    CHECK(gate.finish({f.owner,f.seq,129,true})==Gate::Outcome::terminal);
}
}

int main() {
    CHECK(formal_single640_shape(128,512,640,1));
    CHECK(!formal_single640_shape(128,512,512,1));
    CHECK(!formal_single640_shape(128,512,640,2));
    CHECK(!formal_single640_shape(128,511,640,1));
    Fixture f;
    for (unsigned i=0;i<640;i+=128) f.fill128(i);
    CHECK(f.capture.ledger().epoch().committed==640 && f.capture.begin(640,1)==Status::limit);
    row(0);row(1);row(10);
    terminal(false);terminal(true);
    integrated_proxy(0); integrated_proxy(1023); integrated_proxy(0b0010010011);
    integrated_proxy(0b0010010011,1);
    std::cout<<"SAW_ALL_LAYER_SELECTION_PASS resident=640 single_only=true no_post_dispatch_fallback=true\n";
}
