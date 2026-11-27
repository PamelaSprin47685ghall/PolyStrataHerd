#include <dflash2/proposal.hpp>
#include <stdexcept>
#include <vector>
#include <cstdio>
using namespace herd::dflash2;
void check(bool b) { if (!b) throw std::runtime_error("proposal orchestration test failed"); }
TensorView view(std::vector<float>& x, int width, int rows) {
 return {"test", reinterpret_cast<const uint8_t*>(x.data()), x.size()*sizeof(float), 0, {uint64_t(width),uint64_t(rows)}};
}
int main() {
 constexpr int hidden=2048, vocab=248320;
 // For distance < window, the oldest visible prefix is first-window+1.
 check(visible_prefix_rows(0, 2048)==0);
 check(visible_prefix_rows(5, 0)==5);
 check(visible_prefix_rows(2047, 2048)==2047);
 check(visible_prefix_rows(2048, 2048)==2047);
 check(visible_prefix_rows(262144, 2048)==2047);
 check(visible_prefix_rows(5, 1)==0);
 try { visible_prefix_rows(5,-1); throw std::runtime_error("negative window accepted"); }
 catch(const std::invalid_argument&) {}
 std::vector<float> p(hidden,0), a(vocab,0), b(vocab,0); p[0]=1; a[41]=2; b[100]=1;
 Selector selector(view(p,hidden,1),view(a,1,vocab),view(b,1,vocab),2);
 ProposalOps ops;
 ops.embeddings=[](const std::vector<int32_t>& ids) {
  check(ids == std::vector<int32_t>({41,248077,248077})); return std::vector<float>(3*hidden,0);
 };
 ops.forward=[](const std::vector<float>& e,const std::vector<int64_t>& pos) {
  check(e.size()==3*hidden && pos==std::vector<int64_t>({10,11,12}));
  std::vector<float> x(3*hidden,0); x[0]=-99; x[hidden]=2; x[2*hidden]=3; return x;
 };
 ops.logits=[](const float* x,int n) {
  check(n==2 && x[0]==2 && x[hidden]==3);
  std::vector<float> l(size_t(n)*vocab,-10); for(int i=0;i<n;++i){l[size_t(i)*vocab+99]=3;l[size_t(i)*vocab+100]=2;} return l;
 };
 auto result=select_proposals(ops,selector,41,10,3,0);
 check(result.size()==2 && result[0].token==100 && result[1].token==99);
 try { select_proposals(ops,selector,41,10,1,0); throw std::runtime_error("accepted invalid block"); }
 catch(const std::invalid_argument&) {}
 std::puts("DFlash2 proposal orchestration passed");
}
