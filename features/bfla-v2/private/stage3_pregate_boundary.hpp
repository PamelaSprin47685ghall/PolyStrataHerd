#pragma once

// Private CPU protocol for a native store -> read -> pre-gate observation.
#include "bfla_v2/stage3_q8_full.hpp"

namespace herd::bfla_v2::stage3::pregate {
enum class Route { short_q8, staged_q8_f16_work };
constexpr unsigned min_staged_rows=32, max_rows=128, max_context=8192;

struct Call {
    const void *engine, *block, *stream;
    unsigned layer, begin, rows, sample;
    const float *query, *gates;
    float* output;
    Backing backing;
};
struct Gate {
    float* output;
    const float* gate;
    int width, rows, stride;
    bool one_gate;
    const void* stream;
};
struct Packet {
    Route route;
    unsigned layer, begin, rows, sample;
    const void* stream;
    const float *query, *native_pre_gate;
    Backing read_only_q8;
};

// Caller serializes one scope around the original attention call. This
// protocol does not authenticate a HIP stream/fence or install any hook.
class Scope {
public:
    explicit Scope(Call c):c_(c) {
        if (!c.engine || !c.block || !c.stream || !c.query || !c.gates || !c.output ||
            c.layer<3 || c.layer>39 || c.layer%4!=3 || !c.rows || c.rows>max_rows ||
            c.begin>=max_context || c.rows>max_context-c.begin ||
            c.sample<c.begin || c.sample-c.begin>=c.rows ||
            c.backing.ready_exclusive!=c.begin+c.rows)
            reject("invalid Stage3 narrow attention scope");
        for (const auto x:{c.backing.key,c.backing.value})
            if (!x.codes || !x.scales || x.code_count<c.backing.ready_exclusive*code_stride ||
                x.scale_count<c.backing.ready_exclusive*scale_stride)
                reject("invalid Stage3 backing");
    }
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;

    template<class Store>
    void store(const void* e,const void* b,unsigned pos,unsigned rows,Store native_store) {
        if (state_!=State::open || e!=c_.engine || b!=c_.block || pos!=c_.begin || rows!=c_.rows)
            reject("Stage3 store missing, repeated or out of scope");
        state_=State::busy;
        try {
            native_store();
            if (state_!=State::busy) reject("Stage3 store callback reentered its scope");
            state_=State::stored;
        }
        catch(...) { state_=State::failed; throw; }
    }

    template<class Capture,class Forward>
    void gate(Gate g,Capture witness,Forward native_gate) {
        if (state_!=State::stored || g.output!=c_.output || g.gate!=c_.gates+width ||
            g.width!=static_cast<int>(width) || g.rows!=static_cast<int>(c_.rows*q_heads) ||
            g.stride!=static_cast<int>(2*width) || g.one_gate || g.stream!=c_.stream)
            reject("Stage3 wrong or premature pre-gate boundary");
        state_=State::busy;
        try {
            const auto row=static_cast<std::size_t>(c_.sample-c_.begin);
            auto view=c_.backing;
            view.ready_exclusive=c_.sample+1;
            for (auto* plane:{&view.key,&view.value}) {
                plane->code_count=view.ready_exclusive*code_stride;
                plane->scale_count=view.ready_exclusive*scale_stride;
            }
            witness(Packet{c_.rows>=min_staged_rows?Route::staged_q8_f16_work:Route::short_q8,
                           c_.layer,c_.begin,c_.rows,c_.sample,c_.stream,
                           c_.query+row*q_heads*width,c_.output+row*q_heads*width,view});
            if (state_!=State::busy) reject("Stage3 witness reentered its scope");
            native_gate(); // only the original math may mutate output
            if (state_!=State::busy) reject("Stage3 gate callback reentered its scope");
            state_=State::gated;
        } catch(...) { state_=State::failed; throw; }
    }
    void finish() {
        if (state_!=State::gated) reject("Stage3 missing native gate");
        state_=State::closed;
    }
private:
    enum class State { open, busy, stored, gated, failed, closed };
    Call c_;
    State state_=State::open;

    [[noreturn]] void reject(const char* why) {
        state_=State::failed;
        throw std::logic_error(why);
    }
};
} // namespace herd::bfla_v2::stage3::pregate
