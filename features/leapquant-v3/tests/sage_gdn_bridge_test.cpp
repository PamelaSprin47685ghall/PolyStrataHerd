#include "leapquant/sage_gdn_bridge.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while (false)

template<class F> void rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::logic_error("expected invalid_argument");
}
int main() try {
  using namespace herd::leapquant;
  constexpr std::size_t d=32, h=3;
  const Settings cfg{2,0,false};
  rejects([&] { sage::HeadBridge bad({31,2,4},3,cfg); });
  rejects([&] { sage::HeadBridge bad({32,0,4},3,cfg); });
  rejects([&] { sage::HeadBridge bad({32,3,4},3,cfg); });
  sage::HeadBridge b({d,2,4},h,cfg);
  std::vector<float> native(b.matrix_floats()), qkv(b.qkv_floats()), decay(4), share(4);
  native[(h*d+6)*d+2]=1.0f; // key 2, value 6, not its transpose.
  rejects([&] { b.capture(1,7,native.data(),native.size()-1); });
  b.capture(1,7,native.data(),native.size());
  Vector query(d); query[2]=1;
  CHECK(std::abs(b.readout(1,query)[6]-1) < 1e-12);
  CHECK(b.readout(1,query)[2] == 0);
  rejects([&] { b.begin(1,8,3); });
  auto lease=b.begin(1,7,3);
  rejects([&] { b.capture(2,0,native.data(),native.size()); });
  qkv[d+2]=1; qkv[3*d+3]=1; qkv[(4+h)*d+6]=2; // h%2==1, distinct Q/K and V.
  decay[h]=1; share[h]=1;
  rejects([&] { b.advance(1,lease,8,qkv.data(),qkv.size(),decay.data(),share.data(),4); });
  auto step=[&](std::uint64_t pos) {
    return b.advance(1,lease,pos,qkv.data(),qkv.size(),decay.data(),share.data(),4);
  };
  CHECK(std::abs(step(7)[6]-1) < 1e-12);
  CHECK(b.position(1)==7 && b.readout(1,query)[6] > 0.99);
  (void) step(8); (void) step(9);
  rejects([&] { b.finish(1,lease,4); });
  b.finish(1,lease,1); // Decline the step that crossed the encoding boundary.
  CHECK(b.position(1)==8);
  Vector normalized_key(d); normalized_key[3]=1;
  CHECK(std::abs(b.readout(1,normalized_key)[6]-2) < 1e-12);
  const auto prior=lease; lease=b.begin(1,8,2); share[h]=2;
  rejects([&] { b.finish(1,prior,0); });
  rejects([&] { (void) step(8); });
  b.finish(1,lease,0);
  CHECK(b.position(1)==8);
  rejects([&] { b.capture(1,0,native.data(),native.size()); });
  b.capture(2,std::numeric_limits<std::uint64_t>::max(),native.data(),native.size());
  rejects([&] { b.begin(2,std::numeric_limits<std::uint64_t>::max(),1); });
  rejects([&] { (void) b.position(1); });
  CHECK(b.position(2)==std::numeric_limits<std::uint64_t>::max());
  return 0;
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
