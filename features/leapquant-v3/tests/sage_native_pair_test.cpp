#include "leapquant/sage_native_pair.hpp"
#include <iostream>

using herd::leapquant::sage::NativePair;

#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while(false)
template<class F> void rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::logic_error("expected rejection");
}

int main() try {
  rejects([] { NativePair wrong({32,1,2},3); });
  rejects([] { NativePair wrong({32,1,257},0); });
  NativePair state({32,1,2},4);
  CHECK(state.past_floats()==384 && state.matrix_floats()==2048);
  std::vector<float> past(384,11), matrix(2048,22), restored(384+2048,-1);
  auto pair=[&](auto& obj, std::uint64_t g, std::uint64_t pos) {
    obj.reset(g,pos,past.data(),past.size(),matrix.data(),matrix.size());
  };
  pair(state,1,9);
  auto original = state.view(1);
  CHECK(original->layer==4 && original->past_floats==384);
  CHECK(original->packed[383]==11 && original->packed[384]==22);
  auto trial=state.begin(1,9,3);
  rejects([&]{ pair(state,2,0); });
  past[383]=31;
  matrix.back()=42;
  rejects([&]{ state.stage(1,trial,13,past.data(),384,matrix.data(),2048); });
  rejects([&]{ state.stage(1,trial,11,past.data(),383,matrix.data(),2048); });
  matrix.back()=std::numeric_limits<float>::infinity();
  rejects([&]{ state.stage(1,trial,11,past.data(),384,matrix.data(),2048); });
  CHECK(state.view(1)==original);
  matrix.back()=42;
  state.stage(1,trial,11,past.data(),384,matrix.data(),2048);
  CHECK(state.view(1)==original);
  rejects([&]{ state.finish(1,trial,3); });
  rejects([&]{ state.finish(1,trial+1,2); });
  CHECK(state.view(1)==original);
  state.finish(1,trial,2);
  auto accepted=state.view(1);
  CHECK(accepted->position==11 && accepted->packed[383]==31 && accepted->packed.back()==42);
  CHECK(original->packed[383]==11 && original->packed.back()==22);
  rejects([&]{ state.restore(1,9,restored.data(),restored.size()); });
  rejects([&]{ state.restore(1,11,restored.data(),restored.size()-1); });
  CHECK(std::all_of(restored.begin(),restored.end(),[](float f){return f==-1;}));
  state.restore(1,11,restored.data(),restored.size());
  CHECK(restored==accepted->packed);

  auto discard=state.begin(1,11,1);
  state.stage(1,discard,12,past.data(),384,matrix.data(),2048);
  state.finish(1,discard,0);
  CHECK(state.view(1)==accepted);
  rejects([&]{ state.finish(1,discard,1); });
  matrix[0]=std::numeric_limits<float>::quiet_NaN();
  rejects([&]{ pair(state,2,0); });
  CHECK(state.view(1)==accepted);
  matrix[0]=50;
  pair(state,2,std::numeric_limits<std::uint64_t>::max());
  rejects([&]{ state.view(1); });
  rejects([&]{ state.begin(2,std::numeric_limits<std::uint64_t>::max(),1); });
  CHECK(accepted->position==11);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
