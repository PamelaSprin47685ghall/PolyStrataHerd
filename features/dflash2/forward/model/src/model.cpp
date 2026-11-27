#include <dflash2/model.hpp>
#include <dflash2/attention.hpp>
#include <dflash2/dynamic_conv.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace herd::dflash2 {
namespace {
size_t count(int a, int b) {
    if (a < 0 || b <= 0 || size_t(a) > std::numeric_limits<size_t>::max() / size_t(b))
        throw std::invalid_argument("DFlash2 forward: invalid matrix dimensions");
    return size_t(a) * size_t(b);
}
void need(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
void norm(std::vector<float>& x, int rows, int width, const std::vector<float>& w, float eps) {
    rms_norm_heads(x.data(), rows, 1, width, w.data(), eps);
}
std::vector<float> proj(const MatrixProvider& p, Matrix m, int layer, const float* x,
                        int rows, int input, int output) {
    std::vector<float> y(count(rows, output));
    if (rows) p.project(m, layer, x, y.data(), rows, input, output);
    return y;
}
std::vector<float> conv(const MatrixProvider& p, Matrix m, int layer,
                        const std::vector<float>& x, int rows, int hidden,
                        int groups, int group_size, int kernel, const std::vector<float>& base,
                        std::vector<float>& dynamic_finish) {
    const int half = kernel * groups;
    auto projected = proj(p, m, layer, x.data(), rows, hidden, 2 * half);
    std::vector<float> dynamic_prepare(count(rows, half));
    dynamic_finish.resize(count(rows, half));
    for (int r = 0; r < rows; ++r) {
        std::copy_n(projected.data() + size_t(r) * 2 * half, half, dynamic_prepare.data() + size_t(r) * half);
        std::copy_n(projected.data() + size_t(r) * 2 * half + half, half, dynamic_finish.data() + size_t(r) * half);
    }
    std::vector<float> result(count(rows, hidden));
    grouped_dynamic_conv(x.data(), dynamic_prepare.data(), base.data(), result.data(), rows, hidden, group_size, kernel);
    return result;
}
void finish_conv(const std::vector<float>& in, const std::vector<float>& dynamic,
                 const std::vector<float>& base, int rows, int hidden, int group_size,
                 int kernel, std::vector<float>& residual) {
    std::vector<float> result(count(rows, hidden));
    grouped_dynamic_conv(in.data(), dynamic.data(), base.data() + size_t(kernel) * hidden,
                         result.data(), rows, hidden, group_size, kernel);
    for (size_t i = 0; i < result.size(); ++i) residual[i] += result[i];
}
}
std::vector<float> forward(const ModelWeights& m, const MatrixProvider& p,
                           const float* features, int ctx, const int64_t* ctx_pos,
                           const float* embedding, int rows, const int64_t* pos) {
    need(m.hidden > 0 && m.intermediate > 0 && m.taps > 0 && m.group_size > 0 && m.kernel > 0 &&
         m.hidden % m.group_size == 0 && m.query_heads > 0 && m.kv_heads > 0 &&
         m.query_heads % m.kv_heads == 0 && m.head_dim > 0 && m.rotary_dim >= 0 &&
         m.rotary_dim <= m.head_dim && m.rotary_dim % 2 == 0 && m.epsilon > 0 &&
         std::isfinite(m.epsilon) && m.rope_theta > 0 && std::isfinite(m.rope_theta) &&
         m.sliding_window >= 0 && !m.layers.empty() && ctx >= 0 && rows > 0 && rows <= 8 &&
         embedding && pos && (!ctx || (features && ctx_pos)), "DFlash2 forward: invalid shape or pointer");
    need(m.hidden <= std::numeric_limits<int>::max() / m.taps &&
         m.query_heads <= std::numeric_limits<int>::max() / m.head_dim &&
         m.kv_heads <= std::numeric_limits<int>::max() / m.head_dim &&
         m.kernel <= std::numeric_limits<int>::max() / 2 / (m.hidden / m.group_size) &&
         ctx <= std::numeric_limits<int>::max() - rows, "DFlash2 forward: shape overflow");
    const int h=m.hidden, ff=m.intermediate, qwidth=m.query_heads*m.head_dim;
    const int kvwidth=m.kv_heads*m.head_dim, groups=h/m.group_size;
    need(m.context_norm.size()==size_t(h) && m.output_norm.size()==size_t(h), "DFlash2 forward: norm shape");
    const size_t base_size=count(2*m.kernel,h);
    for (const auto& l:m.layers)
        need(l.attention_norm.size()==size_t(h) && l.ffn_norm.size()==size_t(h) &&
             l.query_norm.size()==size_t(m.head_dim) && l.key_norm.size()==size_t(m.head_dim) &&
             l.attention_conv_base.size()==base_size && l.ffn_conv_base.size()==base_size,
             "DFlash2 forward: layer weight shape");
    auto context=proj(p,Matrix::Context,-1,features,ctx,h*m.taps,h);
    if (ctx) norm(context,ctx,h,m.context_norm,m.epsilon);
    std::vector<float> hidden(embedding,embedding+count(rows,h));
    std::vector<int64_t> positions; positions.reserve(size_t(ctx)+rows);
    if (ctx) positions.insert(positions.end(),ctx_pos,ctx_pos+ctx);
    positions.insert(positions.end(),pos,pos+rows);
    for (size_t li=0;li<m.layers.size();++li) {
        const auto& l=m.layers[li];
        auto x=hidden; norm(x,rows,h,l.attention_norm,m.epsilon);
        std::vector<float> adyn;
        auto a=conv(p,Matrix::AttnConv,int(li),x,rows,h,groups,m.group_size,m.kernel,l.attention_conv_base,adyn);
        auto q=proj(p,Matrix::Query,int(li),a.data(),rows,h,qwidth);
        auto kc=proj(p,Matrix::Key,int(li),context.data(),ctx,h,kvwidth);
        auto kb=proj(p,Matrix::Key,int(li),a.data(),rows,h,kvwidth);
        auto vc=proj(p,Matrix::Value,int(li),context.data(),ctx,h,kvwidth);
        auto vb=proj(p,Matrix::Value,int(li),a.data(),rows,h,kvwidth);
        kc.insert(kc.end(),kb.begin(),kb.end()); vc.insert(vc.end(),vb.begin(),vb.end());
        std::vector<float> att(count(rows,qwidth));
        attention(q.data(),kc.data(),vc.data(),rows,ctx+rows,m.query_heads,m.kv_heads,m.head_dim,
                  l.query_norm.data(),l.key_norm.data(),pos,positions.data(),m.epsilon,m.rotary_dim,
                  m.rope_theta,false,m.sliding_window,att.data());
        auto out=proj(p,Matrix::Output,int(li),att.data(),rows,qwidth,h);
        finish_conv(out,adyn,l.attention_conv_base,rows,h,m.group_size,m.kernel,hidden);
        x=hidden; norm(x,rows,h,l.ffn_norm,m.epsilon);
        std::vector<float> fdyn;
        auto f=conv(p,Matrix::FfnConv,int(li),x,rows,h,groups,m.group_size,m.kernel,l.ffn_conv_base,fdyn);
        auto gate=proj(p,Matrix::Gate,int(li),f.data(),rows,h,ff);
        auto up=proj(p,Matrix::Up,int(li),f.data(),rows,h,ff);
        for (size_t i=0;i<gate.size();++i) gate[i]=(gate[i]/(1.0f+std::exp(-gate[i])))*up[i];
        auto down=proj(p,Matrix::Down,int(li),gate.data(),rows,ff,h);
        finish_conv(down,fdyn,l.ffn_conv_base,rows,h,m.group_size,m.kernel,hidden);
    }
    norm(hidden,rows,h,m.output_norm,m.epsilon);
    return hidden;
}
}  // namespace herd::dflash2
