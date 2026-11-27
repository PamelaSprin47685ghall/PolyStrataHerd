#include <dflash2/selector.hpp>
#include <cstdio>
#include <vector>
int main(int argc,char** argv) {
 if(argc!=2) return 2;
 herd::dflash2::Loader loader(argv[1]);
 herd::dflash2::Selector selector(loader.tensor("selector_hidden.weight"),loader.tensor("selector_predecessor.weight"),loader.tensor("selector_successor.weight"),16);
 std::vector<float> hidden(2048,0.01f), logits(248320,-10.0f);
 for(int i=0;i<16;++i) logits[100+i]=-0.1f*i;
 auto result=selector.select(hidden.data(),logits.data(),1,248044,0);
 if(result.size()!=1 || result[0].candidates.size()!=16) return 1;
 std::printf("real Q4_K_M selector produced token %d\n",result[0].token);
}
