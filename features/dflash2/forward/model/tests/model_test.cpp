#include <dflash2/model.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace herd::dflash2;
namespace {
void require(bool x, const char* msg) { if (!x) throw std::runtime_error(msg); }
struct Matrices : MatrixProvider {
    mutable int calls=0;
    void project(Matrix m,int layer,const float* x,float* y,int rows,int in,int out) const override {
        require((m==Matrix::Context)==(layer==-1),"wrong matrix layer");
        ++calls;
        for (int r=0;r<rows;++r) for(int j=0;j<out;++j) {
            float v=0;
            switch(m) {
                case Matrix::Context: for(int t=0;t<in/out;++t) v+=x[r*in+t*out+j]; break;
                case Matrix::AttnConv: case Matrix::FfnConv: v=0; break;
                case Matrix::Query: case Matrix::Key: v=0; break;
                case Matrix::Value: case Matrix::Output: case Matrix::Gate:
                case Matrix::Up: case Matrix::Down: v=x[r*in+j%in]; break;
            }
            y[r*out+j]=v;
        }
    }
};
ModelWeights model() {
    ModelWeights m; m.hidden=2; m.intermediate=2; m.query_heads=1; m.kv_heads=1;
    m.head_dim=2; m.taps=2; m.group_size=1; m.kernel=2; m.sliding_window=10;
    m.rotary_dim=0; m.epsilon=1e-6f; m.context_norm={1,1}; m.output_norm={1,1};
    LayerWeights l; l.attention_norm={1,1}; l.ffn_norm={1,1}; l.query_norm={1,1}; l.key_norm={1,1};
    // prepare and finish are identities: offset zero 1; offset one 0.
    l.attention_conv_base={1,1,0,0, 1,1,0,0}; l.ffn_conv_base=l.attention_conv_base;
    m.layers.assign(6,l); return m;
}
}
int main() {
    try {
        auto m=model(); Matrices p;
        const float context[]={1,0, 0,1}; const int64_t cp[]={0};
        const float embeddings[]={1,2, 2,1}; const int64_t bp[]={1,2};
        // Independent hand calculation for one layer. Q=K=0 gives uniform
        // attention over the context and both (non-causally visible) block
        // rows; dynamic convolution prepare/finish are identity.
        auto one=m; one.layers.resize(1);
        const double eps=one.epsilon;
        const auto normalize=[&](double a,double b) {
            const double inv=1.0/std::sqrt((a*a+b*b)/2.0+eps);
            return std::vector<double>{a*inv,b*inv};
        };
        const auto ctx=normalize(1,1), first=normalize(1,2), second=normalize(2,1);
        const double a0=(ctx[0]+first[0]+second[0])/3;
        const double a1=(ctx[1]+first[1]+second[1])/3;
        auto expected=[&](double x,double y) {
            const double r0=x+a0, r1=y+a1;
            const auto f=normalize(r0,r1);
            const double y0=r0+(f[0]/(1+std::exp(-f[0])))*f[0];
            const double y1=r1+(f[1]/(1+std::exp(-f[1])))*f[1];
            return normalize(y0,y1);
        };
        const auto want0=expected(1,2), want1=expected(2,1);
        const auto got=forward(one,p,context,1,cp,embeddings,2,bp);
        for(int d=0;d<2;++d) {
            require(std::fabs(got[d]-want0[d])<2e-6,"row 0 independent numerical oracle");
            require(std::fabs(got[2+d]-want1[d])<2e-6,"row 1 independent numerical oracle");
        }
        p.calls=0;
        auto out=forward(m,p,context,1,cp,embeddings,2,bp);
        require(out.size()==4,"output shape");
        require(p.calls==1+6*11,"all six layers projected");
        require(std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]) && std::isfinite(out[3]),"finite");
        require(out[0]>0 && out[1]>out[0] && out[2]>out[3],"nontrivial input propagated");
        for(int i=0;i<2;++i) require(std::fabs((out[2*i]*out[2*i]+out[2*i+1]*out[2*i+1])/2-1)<2e-5,"final norm");
        auto copy=forward(m,p,context,1,cp,embeddings,2,bp);
        require(out==copy,"deterministic");
        // Removing prefix rows outside the sliding-window mask must not alter
        // outputs, including later block rows and multiple drafter layers.
        auto windowed=m; windowed.sliding_window=4;
        float long_context[8*4]; int64_t long_positions[8];
        for(int i=0;i<8;++i) {
            long_positions[i]=i;
            for(int j=0;j<4;++j) long_context[i*4+j]=float(1+i*4+j)/13;
        }
        const int64_t block_positions[]={8,9};
        auto full=forward(windowed,p,long_context,8,long_positions,embeddings,2,block_positions);
        auto suffix=forward(windowed,p,long_context+5*4,3,long_positions+5,embeddings,2,block_positions);
        require(full==suffix,"masked prefix trimming changes forward result");
        auto changed=m; changed.layers[0].query_norm.pop_back();
        try { (void)forward(changed,p,context,1,cp,embeddings,2,bp); throw std::runtime_error("bad shape accepted"); }
        catch(const std::invalid_argument&) {}
        try { (void)forward(m,p,nullptr,1,cp,embeddings,2,bp); throw std::runtime_error("null accepted"); }
        catch(const std::invalid_argument&) {}
        std::puts("DFlash2 reference forward tests passed"); return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
