// Isolated read-only native state observer; no product modules or server.
#include "native_long_input.hpp"
#include "qwen35_gdn_pair_tracepoint.hpp"
#include <dobby.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string_view>

extern char** environ;
namespace {
using namespace strata::poly;
using namespace herd::kv::p1_native_long;
using namespace herd::leapquant::sage::probe;
using Qwen = Qwen35PairTracepoint::Qwen;
using Block = Qwen35PairTracepoint::Block;
Qwen35PairTracepoint* active = nullptr;

void gdn_hook(Qwen* q, Block& b, int n) {
  if (!active) throw std::logic_error("Leap GDN outside exclusive private replay");
  active->gdn(q,b,n);
}

struct HookSite { void* target; void* replacement; };
HookSite preflight_exclusive_hook() {
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error The private Leap hook needs the pinned Linux x86-64 Itanium C++ ABI
#endif
  // Only this one hook is linked. Do not resolve by a globally shared
  // symbol name or admit callbacks from another engine or image.
  const auto method = &Qwen::gdn;
  struct Encoding { std::uintptr_t code; std::ptrdiff_t adjustment; } data{};
  static_assert(sizeof(data) == sizeof(method));
  std::memcpy(&data,&method,sizeof(data));
  auto* const replacement = reinterpret_cast<void*>(&gdn_hook);
  auto* const target = reinterpret_cast<void*>(data.code);
  if (active || !data.code || (data.code&1u) || data.adjustment || target==replacement)
    throw std::logic_error("unresolved or nonexclusive Leap native target");
  // Refuse an unprepared or already patched method before calling Dobby.
  // The private target explicitly requests the GNU x86-64 16 single-NOP
  // entry policy, verified in the linked binary; another compiler/emitter
  // shape must get its own preflight rather than bypass this one.
  const auto* const text = static_cast<const unsigned char*>(target);
  if (!std::all_of(text,text+16,[](unsigned char b) {return b==0x90;}))
    throw std::logic_error("Leap native GDN hook lacks the expected untouched patch entry");
  return {target,replacement};
}
Qwen35PairTracepoint::NativeGdn install(HookSite site) {
  void* original = nullptr;
  if (DobbyHook(site.target,site.replacement,&original) != 0 ||
      !original || original==site.target || original==site.replacement) {
    // Dobby may have changed the entry: do not unwind as though no hook ran.
    std::fputs("Leap isolated GDN hook failed; terminating private image\n", stderr);
    std::_Exit(1);
  }
  return reinterpret_cast<Qwen35PairTracepoint::NativeGdn>(original);
}

unsigned expert_pin() {
  constexpr std::string_view prefix="STRATA_GPU_EXPERTS=";
  unsigned count=0;
  for (const char* const* p=environ;*p;++p) {
    const std::string_view e=*p;
    if (e.starts_with(prefix)) {
      if (count || !uint_canonical(e.substr(prefix.size()),count) || !count || count>10240)
        throw std::invalid_argument("invalid/duplicate STRATA_GPU_EXPERTS");
    } else if (e.starts_with("STRATA_") || e.starts_with("HERD_"))
      throw std::invalid_argument("Leap admits no other STRATA_/HERD_ options");
  }
  if (!count) throw std::invalid_argument("require one STRATA_GPU_EXPERTS pin");
  return count;
}

void check_experts(const Qwen& q,unsigned count) {
  if (q.total_experts()!=10240 || q.cached_experts()!=static_cast<int>(count) ||
      q.expert_cap_!=static_cast<int>(count) || !q.freeze_experts_ || q.opt_.expert_swaps ||
      q.opt_.cpu_share!=0 || q.opt_.kv_format!=KvFmt::kQ8_0 || q.opt_.kv_resident)
    throw std::logic_error("Leap effective expert/storage profile changed");
}

struct StateClose {
  void operator()(std::FILE* p) const noexcept { (void)std::fclose(p); }
};
using Stream=std::unique_ptr<std::FILE,StateClose>;
Stream fresh(std::string_view file) {
  const auto fd=::open(std::string(file).c_str(),O_CLOEXEC|O_CREAT|O_EXCL|O_WRONLY,0600);
  if (fd<0) throw std::runtime_error("cannot reserve fresh private output");
  auto* f=::fdopen(fd,"wb");
  if (!f) { (void)::close(fd); throw std::runtime_error("cannot open private output stream"); }
  return Stream(f);
}
void write(std::FILE* f,const float* p,std::size_t n) {
  static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
  if (!p || std::fwrite(p,sizeof(float),n,f)!=n) throw std::runtime_error("short private output write");
}
void close_checked(Stream& f) {
  if (std::fclose(f.release())) throw std::runtime_error("private output close failed");
}
void replay(int argc,char** argv) {
  constexpr std::array<std::string_view,9> names{"--model","--layer","--prompt","--prompt-count",
       "--prompt-sha256","--forced","--forced-sha256","--logits-out","--state-out"};
  std::array<std::string_view,names.size()> values{};
  if (argc!=static_cast<int>(2*names.size()+1))
    throw std::invalid_argument("require explicit --model FILE --layer N --prompt FILE "
        "--prompt-count N --prompt-sha256 SHA --forced FILE --forced-sha256 SHA --logits-out FILE --state-out FILE");
  for (int i=1;i<argc;i+=2) {
    const auto which=std::find(names.begin(),names.end(),argv[i]);
    const std::string_view v=argv[i+1];
    if (which==names.end() || v.empty() || v.starts_with("--") ||
        v.find_first_of("\r\n")!=std::string_view::npos || !values[which-names.begin()].empty())
      throw std::invalid_argument("invalid or repeated private Leap replay option");
    values[which-names.begin()]=v;
  }
  unsigned layer=0,prompt_n=0;
  if (!uint_canonical(values[1],layer) || layer>=40 || layer%4==3 ||
      !uint_canonical(values[3],prompt_n) || prompt_n<2 || prompt_n>96 || values[7]==values[8])
    throw std::invalid_argument("invalid GDN layer, prompt count, or output aliases");
  const auto experts=expert_pin();
  const auto prompt=read_tokens(std::string(values[2]),prompt_n,values[4]);
  const auto forced=read_tokens(std::string(values[5]),forced_count,values[6]);
  const auto site=preflight_exclusive_hook();
  const File model(::open(std::string(values[0]).c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC));
  struct stat initial_model{}, final_model{};
  if (model.fd<0 || !read_stat(model.fd,initial_model) || !S_ISREG(initial_model.st_mode))
    throw std::invalid_argument("Leap requires an explicit regular single-file model");
  auto logits_file=fresh(values[7]), state_file=fresh(values[8]);
  Options o;
  o.model="/proc/self/fd/"+std::to_string(model.fd); o.kv_format=KvFmt::kQ8_0;
  o.batch=0; o.max_context=128; o.prompt_batch=128; o.graphs=false; o.window=1;
  o.draft=false; o.kv_resident=0; o.expert_swaps=0; o.cpu_share=0; o.vram_reserve_mib=1024;
  auto engine=Engine::open(o);
  auto* q=dynamic_cast<Qwen*>(engine.get());
  if (!q) throw std::invalid_argument("Leap requires a native Qwen35 engine");
  check_experts(*q,experts);
  Qwen35PairTracepoint probe(*q,layer,1,install(site));
  struct Scope {
    explicit Scope(Qwen35PairTracepoint& t) { active=&t; }
    ~Scope() { active=nullptr; }
  } scope(probe);
  const auto initial=probe.view();
  write(state_file.get(),initial->packed.data(),initial->packed.size());
  std::cout << "LEAP_PAIR_INPUT layer=" << layer << " prompt=" << prompt_n
            << " forced=" << forced_count << " experts=" << experts
            << " prompt_ids_le32_sha256=" << prompt.ids_le32_sha256
            << " forced_ids_le32_sha256=" << forced.ids_le32_sha256 << std::endl;
  std::size_t samples=0,captures=0;
  const auto eval=[&](const std::int32_t* ids,int n,bool wants_logits) {
    probe.eval(ids,n,wants_logits);
    check_experts(*q,experts);
    const auto state=probe.view();
    if (state->generation!=1 || state->layer!=layer ||
        state->position!=static_cast<std::uint64_t>(q->pos()) ||
        state->packed.size()!=initial->packed.size() || state->past_floats!=initial->past_floats)
      throw std::logic_error("Leap capture receipt changed shape");
    ++captures;
    if (wants_logits) {
      const auto* row=q->logits();
      if (!row || !std::all_of(row,row+vocab,[](float x){return std::isfinite(x);}))
        throw std::runtime_error("invalid full-vocabulary native logits");
      write(logits_file.get(),row,vocab);
      ++samples;
    }
  };
  eval(prompt.ids.data(),static_cast<int>(prompt_n)-1,false);
  eval(&prompt.ids.back(),1,true);
  for (const auto& id:forced.ids) eval(&id,1,true);
  const auto final=probe.view();
  if (samples!=33 || captures!=34 || final->position!=prompt_n+forced_count ||
      !read_stat(model.fd,final_model) || !same_stat(initial_model,final_model))
    throw std::runtime_error("incomplete Leap replay or model identity changed");
  write(state_file.get(),final->packed.data(),final->packed.size());
  close_checked(logits_file);
  close_checked(state_file);
  std::cout << "LEAP_PAIR_DONE pos=" << final->position << " captures=" << captures
            << " samples=" << samples << " logits_bytes=" << samples*vocab*sizeof(float)
            << " state_images=2 past_floats=" << final->past_floats
            << " matrix_floats=" << final->packed.size()-final->past_floats
            << " state_bytes=" << 2*final->packed.size()*sizeof(float) << std::endl;
  if (!std::cout) throw std::runtime_error("cannot publish Leap completion receipt");
}
}
int main(int argc,char** argv) {
  try { replay(argc,argv); return 0; }
  catch (const std::exception& e) {std::cerr << "Leap GDN pair replay: " << e.what() << '\n'; return 1;}
}
