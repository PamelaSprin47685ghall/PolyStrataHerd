// Opt-in diagnostic only. Never enable in production.
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <qwen35.hpp>
using namespace strata::poly;
namespace {
using Eval = void(*)(Engine*,const int32_t*,int,bool);
using Read = bool(*)(Engine*,const int32_t*,int,const Engine::Mark*,int,const std::function<bool(int,int)>*,const Engine::CoRead*,int);
using Window = void(*)(Engine*,const int32_t*,int);
using Keep = void(*)(Engine*,int);
using Step = void(*)(Engine*,const int*,const int32_t*,int);
using StepGuess = void(*)(Engine*,const int*,const int32_t*,int,const int32_t*);
using Tail = void(*)(Qwen35*,Layer&,int,int);
Eval orig_eval; Read orig_read; Window orig_window; Keep orig_keep; Step orig_step; StepGuess orig_step_guess; Tail orig_tail;
void report(const char* name,const char* event,Engine* e,int n) {
 std::fprintf(stderr,"[callmap] %s %s pos=%lld n=%d slots=%d in_step=%d graphs=%d\n",name,event,(long long)e->pos(),n,e->opt_.batch,int(e->in_step_),int(e->opt_.graphs));
}
void eval(Engine* e,const int32_t* t,int n,bool logits) { report("eval","enter",e,n); orig_eval(e,t,n,logits); report("eval","return",e,n); }
bool read(Engine* e,const int32_t* t,int n,const Engine::Mark* m,int nm,const std::function<bool(int,int)>* f,const Engine::CoRead* c,int nc) { report("read","enter",e,n); bool ok=orig_read(e,t,n,m,nm,f,c,nc); report("read","return",e,n); return ok; }
void window(Engine* e,const int32_t* t,int n) { report("window","enter",e,n); orig_window(e,t,n); report("window","return",e,n); }
void keep(Engine* e,int n) { report("keep","enter",e,n); orig_keep(e,n); report("keep","return",e,n); }
void step(Engine* e,const int* s,const int32_t* t,int n) { report("step","enter",e,n); orig_step(e,s,t,n); report("step","return",e,n); }
void step_guess(Engine* e,const int* s,const int32_t* t,int n,const int32_t* g) { report("step_guess","enter",e,n); orig_step_guess(e,s,t,n,g); report("step_guess","return",e,n); }
void tail(Qwen35* e,Layer& layer,int il,int n) { bool target=il==1||il==6||il==11||il==16||il==22||il==27||il==32||il==37; if(target) { std::fprintf(stderr,"[callmap] tail enter layer=%d pos=%lld n=%d slots=%d in_step=%d graphs=%d\n",il,(long long)e->pos(),n,e->opt_.batch,int(e->in_step_),int(e->opt_.graphs)); } orig_tail(e,layer,il,n); if(target) std::fprintf(stderr,"[callmap] tail return layer=%d pos=%lld n=%d slots=%d in_step=%d graphs=%d\n",il,(long long)e->pos(),n,e->opt_.batch,int(e->in_step_),int(e->opt_.graphs)); }
int register_seams() {
 struct Entry {const char* name; const char* symbol; void* replacement; void** origin;};
 Entry es[]={
 {"callmap.eval","_ZN6strata4poly6Engine4evalEPKiib",herd::raw(&eval),reinterpret_cast<void**>(&orig_eval)},
 {"callmap.read","_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi",herd::raw(&read),reinterpret_cast<void**>(&orig_read)},
 {"callmap.window","_ZN6strata4poly6Engine6windowEPKii",herd::raw(&window),reinterpret_cast<void**>(&orig_window)},
 {"callmap.keep","_ZN6strata4poly6Engine4keepEi",herd::raw(&keep),reinterpret_cast<void**>(&orig_keep)},
 {"callmap.step","_ZN6strata4poly6Engine4stepEPKiS3_i",herd::raw(&step),reinterpret_cast<void**>(&orig_step)},
 {"callmap.step_guess","_ZN6strata4poly6Engine4stepEPKiS3_iS3_",herd::raw(&step_guess),reinterpret_cast<void**>(&orig_step_guess)},
 {"callmap.tail","_ZN6strata4poly6Qwen3510layer_tailERNS0_5LayerEii",herd::raw(&tail),reinterpret_cast<void**>(&orig_tail)}};
 for(const auto& x:es) { void* addr=herd::resolve(x.symbol); if(!addr) {std::fprintf(stderr,"callmap: missing %s\n",x.symbol); std::abort();} (void)herd::add_for("dflash2-callmap",x.name,addr,x.replacement,x.origin,nullptr); }
 return int(std::size(es));
}
}
HERD_MODULE(dflash2_callmap,"dflash2-callmap","DFlash2 call trace diagnostic",nullptr,true,nullptr,register_seams,nullptr)
