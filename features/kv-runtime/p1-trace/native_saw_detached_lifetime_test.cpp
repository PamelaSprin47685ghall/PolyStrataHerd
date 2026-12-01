#include "native_saw_detached_lifetime.hpp"
#include <cassert>
#include <new>

using Gate=herd::kv::p1::DetachedLifetime;
using C=Gate::Completion;
int main() {
    Gate g(1), other(1);
    Gate::Token a,b,r,guard,foreign;
    Gate::Span v;
    int backing[4]{};
    auto address=reinterpret_cast<Gate::Word>(backing);
    const Gate::Span left{address,2*sizeof(int)}, right{address+left.bytes,left.bytes};
    assert(g.stage(0,left,1,42,10,a));
    backing[0]=17;
    assert(other.stage(0,left,1,42,10,foreign));
    assert(!g.finish(foreign,C::success_retired,1));
    assert(g.finish(a,C::success_retired,1));
    assert(g.lend(70,11,r,v) && v.begin==address);
    // Recording the same event in a different stream could make a query of
    // the old reader's event observe the wrong recording and free A early.
    assert(!g.stage(1,right,1,42,11,guard) && !guard.serial);
    assert(!g.stage(1,{address+sizeof(int),right.bytes},1,42,11,guard));
    assert(g.stage(1,right,1,42,12,b));
    backing[2]=29;
    assert(g.finish(b,C::success_retired,1));
    // Unsafe implementation: overwriting left with 99 would make the old
    // admitted reader see 99, although both published vectors were correct.
    assert(!g.stage(0,left,1,42,13,guard) && !guard.serial);
    assert(*reinterpret_cast<const int*>(v.begin)==17);
    assert(!g.rebind(2) && !g.retire(r,C::unknown));
    auto wrong=r;
    ++wrong.stream;
    assert(!g.retire(wrong,C::success_retired));
    assert(!g.stage(0,left,1,42,11,guard));
    assert(g.retire(r,C::failed_retired));
    assert(g.stage(0,left,1,42,11,guard)); // actual event reusable after retirement
    assert(!g.finish(guard,C::unknown,1) && !g.rebind(2));
    // Even though another buffer is being read, its new read may not borrow
    // the producer's event while that producer's retirement is still unknown.
    Gate::Token premature;
    assert(!g.lend(70,11,premature,v) && !premature.serial);
    assert(!g.finish(guard,C::success_retired,2));
    Gate::Token newer;
    assert(g.lend(70,11,newer,v) && *reinterpret_cast<const int*>(v.begin)==29);
    assert(!g.retire(r,C::success_retired));
    assert(g.retire(newer,C::success_retired) && g.rebind(2));
    // A slower older writer cannot replace an already published newer one.
    assert(g.stage(0,left,2,42,10,a));
    assert(!g.stage(1,right,2,43,10,b));
    assert(g.stage(1,right,2,43,12,b));
    assert(g.finish(b,C::success_retired,2));
    assert(!g.finish(a,C::success_retired,2));
    assert(g.lend(70,11,newer,v) && v.begin==right.begin);
    assert(g.retire(newer,C::success_retired));
    assert(g.stage(0,left,2,42,12,a));
    assert(!g.finish(a,C::failed_retired,2)); // frees reservation, never publishes
    assert(g.lend(70,12,newer,v) && v.begin==right.begin);
    assert(!g.finish(a,C::success_retired,2)); // old recording cannot be reinterpreted
    assert(g.retire(newer,C::success_retired));
    // Same storage, layout, slot, serial, stream, and fence after full owner
    // teardown. Only the incarnation separates the old receipt from the new.
    alignas(Gate) unsigned char storage[sizeof(Gate)];
    auto* reused=new(storage) Gate(1);
    Gate::Token stale,fresh;
    assert(reused->stage(0,left,1,42,10,stale));
    assert(reused->finish(stale,C::success_retired,1));
    reused->~Gate();
    reused=new(storage) Gate(1);
    assert(reused->stage(0,left,1,42,10,fresh));
    assert(stale.owner==fresh.owner && stale.layout==fresh.layout &&
           stale.serial==fresh.serial && stale.stream==fresh.stream &&
           stale.fence==fresh.fence && stale.owner_incarnation!=fresh.owner_incarnation);
    assert(!reused->finish(stale,C::success_retired,1));
    assert(!reused->lend(70,11,newer,v));
    assert(reused->finish(fresh,C::success_retired,1));
    reused->~Gate();
}
