#include <dflash2/selector.hpp>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace herd::dflash2;
void check(bool b) { if(!b) throw std::runtime_error("selector test failed"); }
TensorView view(std::vector<float>& x,int width,int rows) {
 return {"test",reinterpret_cast<const uint8_t*>(x.data()),x.size()*sizeof(float),0,{uint64_t(width),uint64_t(rows)}};
}
int main() {
 // Check top-k against a complete sort, including ties at the boundary.
 for (int k : {1, 2, 8, 16, 257}) {
  constexpr int vocab = 257;
  std::vector<float> proj{0}, prev(vocab,0), next(vocab,0), hidden{1}, logits(vocab);
  for (int i=0;i<vocab;++i) logits[i]=float((i*73)%19);
  Selector subject(view(proj,1,1),view(prev,1,vocab),view(next,1,vocab),k);
  auto actual=subject.select(hidden.data(),logits.data(),1,0,0);
  std::vector<int32_t> expected(vocab); std::iota(expected.begin(),expected.end(),0);
  std::sort(expected.begin(),expected.end(),[&](int x,int y){return logits[x]==logits[y] ? x<y : logits[x]>logits[y];});
  expected.resize(k); check(actual[0].candidates==expected);
 }
 // Deterministic varied logits with ties match a full reference sort.
 for (int seed=0;seed<40;++seed) {
  constexpr int vocab=1021, k=16;
  std::vector<float> proj{0}, prev(vocab,0), next(vocab,0), hidden{1}, logits(vocab);
  unsigned state=unsigned(seed)+1;
  for(float& value:logits) { state=state*1664525u+1013904223u; value=float((state>>16)%37); }
  Selector subject(view(proj,1,1),view(prev,1,vocab),view(next,1,vocab),k);
  auto actual=subject.select(hidden.data(),logits.data(),1,0,0);
  std::vector<int32_t> expected(vocab); std::iota(expected.begin(),expected.end(),0);
  std::sort(expected.begin(),expected.end(),[&](int x,int y){return logits[x]==logits[y] ? x<y : logits[x]>logits[y];});
  expected.resize(k); check(actual[0].candidates==expected);
  for(int i=0;i<k;++i) check(actual[0].scores[i]==logits[expected[i]]);
 }
 {
  std::vector<float> p{0}, a(50), b(50), h{1}, l(50);
  Selector s(view(p,1,1),view(a,1,50),view(b,1,50),4);
  l[49]=std::numeric_limits<float>::quiet_NaN();
  try { s.select(h.data(),l.data(),1,0,0); check(false); } catch(const std::invalid_argument&) {}
 }
 // Rank one; candidate 1 beats candidate 0 only after context correction.
 std::vector<float> p{1,0},a{0,2,-2},b{0,1,1},h{1,0,1,0},l{3,2,1,3,2,1};
 Selector s(view(p,2,1),view(a,1,3),view(b,1,3),2);
 auto r=s.select(h.data(),l.data(),2,1,0); check(r.size()==2);
 check(r[0].token==1 && r[1].token==1 && r[0].scores[1]==4);
 // Batched projection must equal sequential calls, including the anchor chain.
 for (int n : {1,2,3,7}) {
  constexpr int width=33, rank=5, vocab=19, k=8;
  std::vector<float> weights(width*rank), pred(rank*vocab), succ(rank*vocab), hidden(n*width), logits(n*vocab), u(n);
  for(size_t i=0;i<weights.size();++i) weights[i]=float(int((i*17)%101)-50)/37;
  for(size_t i=0;i<pred.size();++i) { pred[i]=float(int(i%13)-6)/7; succ[i]=float(int(i%17)-8)/9; }
  for(size_t i=0;i<hidden.size();++i) hidden[i]=float(int((i*23)%107)-53)/41;
  for(size_t i=0;i<logits.size();++i) logits[i]=float((i*31)%11);
  for(int i=0;i<n;++i) u[i]=float(i+1)/float(n+1);
  Selector subject(view(weights,width,rank),view(pred,rank,vocab),view(succ,rank,vocab),k);
  for(float temp : {0.0f, 0.7f}) {
   auto batch=subject.select(hidden.data(),logits.data(),n,2,temp,u.data());
   int anchor=2;
   for(int i=0;i<n;++i) {
    auto one=subject.select(hidden.data()+i*width,logits.data()+i*vocab,1,anchor,temp,u.data()+i);
    check(batch[i].candidates==one[0].candidates && batch[i].scores==one[0].scores);
    check(batch[i].probabilities==one[0].probabilities && batch[i].token==one[0].token);
    anchor=one[0].token;
   }
  }
 }
 // A different anchor changes the selected first candidate.
 r=s.select(h.data(),l.data(),1,2,0); check(r[0].token==0);
 float uniform[]{0.99f,0.01f}; r=s.select(h.data(),l.data(),2,1,1,uniform);
 check(r[0].token==1 && r[1].token==0);
 for(auto& step:r) {float sum=0; for(float x:step.probabilities) sum+=x; check(std::fabs(sum-1)<1e-6);}
 try {s.select(h.data(),l.data(),1,3,0); check(false);} catch(const std::invalid_argument&) {}
 puts("dflash2 selector passed");
}
