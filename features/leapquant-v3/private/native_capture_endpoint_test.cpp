#include "native_capture_endpoint.hpp"
#include <iostream>

using herd::leapquant::sage::probe::Endpoint;
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while(false)

template<class F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  REQUIRE(rejected);
}
void run(Endpoint& e, int n, unsigned at, int& original, int& enqueued,
         int calls = 30) {
  for (int i=0; i<calls; ++i)
    e.dispatch(static_cast<unsigned>(i+i/3),at,n,
               [&] { ++original; }, [&] { REQUIRE(original == 6); ++enqueued; });
}

int main() try {
  constexpr auto layer = 6u; // GDN ordinal 5, then the single D2H enqueue.
  Endpoint e({32,1,2},layer,119);
  std::vector<float> initial(e.floats(),3.0f), next(e.floats(),0.0f);
  e.initialize(initial.data(),initial.size());
  auto old=e.view();
  REQUIRE(old->position==0 && old->generation==119 && old->layer==layer);
  e.start(0,3);
  int native=0, enqueued=0, fenced=0;
  run(e,3,0,native,enqueued);
  REQUIRE(native==30 && enqueued==1 && e.view()==old);
  e.publish(3,next.data(),next.size(),[&] {
    REQUIRE(e.view()==old && native==30 && enqueued==1);
    std::fill(next.begin(),next.begin()+e.past_floats(),1.f);
    std::fill(next.begin()+e.past_floats(),next.end(),2.f);
    ++fenced;
  });
  const auto good=e.view();
  REQUIRE(fenced==1 && good->position==3 && old->position==0);
  REQUIRE(good->packed[e.past_floats()-1]==1.f && good->packed[e.past_floats()]==2.f);
  REQUIRE(old->packed[e.past_floats()]==3.f);

  // Short/mispositioned/native-failed and non-finite copy attempts stay private.
  for(int mode=0; mode<5; ++mode) {
    Endpoint trial({32,1,2},layer,119);
    trial.initialize(initial.data(),initial.size());
    auto before=trial.view();
    trial.start(0,3);
    int calls=0, copies=0, waits=0;
    if (mode==0) {
      rejects([&] { trial.dispatch(1,0,3,[&]{++calls;},[&]{++copies;}); });
      REQUIRE(calls==0 && copies==0);
    } else if (mode==1) {
      run(trial,3,0,calls,copies,29);
      rejects([&] {trial.publish(3,next.data(),next.size(),[&]{++waits;});});
      REQUIRE(waits==0);
    } else if (mode==2) {
      run(trial,3,0,calls,copies);
      rejects([&] {trial.publish(2,next.data(),next.size(),[&]{++waits;});});
      REQUIRE(waits==0);
    } else if (mode==3) {
      run(trial,3,0,calls,copies);
      rejects([&] {trial.publish(3,next.data(),next.size(),[&]{
        ++waits;
        throw std::runtime_error("mock device failure");
      });});
      REQUIRE(waits==1);
    } else {
      run(trial,3,0,calls,copies);
      rejects([&] {trial.publish(3,next.data(),next.size(),[&] {
        ++waits;
        next.back()=std::numeric_limits<float>::infinity();
      });});
      REQUIRE(waits==1);
    }
    rejects([&] { (void)trial.view(); });
    REQUIRE(before->position==0 && before->packed.back()==3.f);
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
