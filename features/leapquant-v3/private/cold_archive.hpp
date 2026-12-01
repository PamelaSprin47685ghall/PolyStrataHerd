#pragma once

#include "cold_retention_gate.hpp"
#include "leapquant/window.hpp"
#include <bit>
#include <cmath>
#include <span>
#include <stdexcept>

namespace herd::leapquant::sage::probe::cold_archive {
namespace r=cold_retention;
static_assert(sizeof(float)==4 && sizeof(double)==8 &&
              std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);
using Bytes=std::vector<std::uint8_t>;
using View=std::span<const std::uint8_t>;
using Digest=r::Pin (*)(View);
constexpr std::size_t H=32,D=128;
constexpr std::array<std::uint8_t,8> magic{'L','Q','R','E','T','v','1',0};
constexpr std::array<std::uint32_t,10> geometry{1,256,0,32,128,128,3,2,2,1};
struct Subject {r::Key key; r::Pin source,trajectory;};
inline void need(bool ok,const char* s) {if(!ok) throw std::invalid_argument(s);}
inline bool nonzero(const r::Pin& p){return std::any_of(p.begin(),p.end(),[](auto x){return x!=0;});}
inline void validate(const Subject& s){
    const auto& k=s.key;
    need(nonzero(k.model)&&nonzero(s.source)&&nonzero(s.trajectory)&&k.run&&k.generation&&
         !k.layer&&k.position>=19&&k.position<=127&&(k.position-19)%2==0,"unsupported archive subject");
}
template<class U> inline U get(View b,std::size_t at){
    need(at<=b.size()&&sizeof(U)<=b.size()-at,"truncated LE field");
    U x=0;
    for(std::size_t j=0;j<sizeof(U);++j)x|=static_cast<U>(b[at+j])<<(8*j);
    return x;
}
template<class U> inline void put(Bytes& b,std::size_t at,U x){
    need(at<=b.size()&&sizeof(U)<=b.size()-at,"short LE destination");
    for(std::size_t j=0;j<sizeof(U);++j)b[at+j]=static_cast<std::uint8_t>(x>>(8*j));
}
inline float get_float(View b,std::size_t at){return std::bit_cast<float>(get<std::uint32_t>(b,at));}
inline double get_double(View b,std::size_t& at){
    const auto x=std::bit_cast<double>(get<std::uint64_t>(b,at));at+=8;
    need(std::isfinite(x),"nonfinite archive component");return x;
}
inline void put_double(Bytes& b,std::size_t& at,double x){
    need(std::isfinite(x),"nonfinite archive component");
    put(b,at,std::bit_cast<std::uint64_t>(x));at+=8;
}
inline void pin(Bytes& b,std::size_t at,const r::Pin& p){std::copy(p.begin(),p.end(),b.begin()+at);}
inline bool is_pin(View b,std::size_t at,const r::Pin& p){return std::equal(p.begin(),p.end(),b.begin()+at);}
inline void past_values(View b){
    need(b.size()==r::exact_past,"wrong exact past size");
    for(std::size_t i=0;i<b.size();i+=4)need(std::isfinite(get_float(b,i)),"nonfinite original past");
}

inline Bytes encode(View dense,const Subject& s,Digest sha){
    validate(s);
    need(sha&&dense.size()==r::dense_bytes,"wrong dense pair extent");
    past_values(dense.first(r::exact_past));
    Bytes b(r::archive_bytes);
    std::copy(magic.begin(),magic.end(),b.begin());
    for(std::size_t i=0;i<geometry.size();++i)put(b,8+4*i,geometry[i]);
    const std::array<std::uint64_t,6> u{s.key.generation,s.key.run,s.key.position,
        r::archive_bytes-r::header_bytes,r::exact_past,r::encoded_matrix};
    for(std::size_t i=0;i<u.size();++i)put(b,48+8*i,u[i]);
    pin(b,96,s.key.model); pin(b,160,s.source); pin(b,192,s.trajectory);
    std::copy_n(dense.begin(),r::exact_past,b.begin()+r::header_bytes);
    std::size_t at=r::header_bytes+r::exact_past;
    for(std::size_t h=0;h<H;++h){
        Vector m(D*D);
        for(std::size_t k=0;k<D;++k)for(std::size_t v=0;v<D;++v)
            m[k*D+v]=get_float(dense,r::exact_past+4*(h*D*D+v*D+k));
        const auto enc=Boundary::encode(Matrix(D,D,std::move(m)),2,true);
        put_double(b,at,enc.quant_scale());
        for(auto x:enc.row_scales())put_double(b,at,x);
        for(const auto* f:{&enc.left_factors(),&enc.right_factors()})
            for(std::size_t j=0;j<2;++j)for(std::size_t c=0;c<D;++c)
                put_double(b,at,j<f->size()?(*f)[j][c]:0.);
        for(auto c:enc.codes())b[at++]=static_cast<std::uint8_t>(c);
    }
    need(at==r::archive_bytes,"wrong populated encoder extent");
    pin(b,128,sha(View(b).subspan(r::header_bytes)));
    return b;
}

inline View validate_frame(View b,const Subject& s,const r::Pin& expected_archive,Digest sha){
    validate(s);
    need(sha&&b.size()==r::archive_bytes&&nonzero(expected_archive),"wrong archive extent or authority");
    need(sha(b)==expected_archive&&std::equal(magic.begin(),magic.end(),b.begin()),"wrong archive pin or magic");
    for(std::size_t i=0;i<geometry.size();++i)need(get<std::uint32_t>(b,8+4*i)==geometry[i],"wrong geometry");
    const std::array<std::uint64_t,6> u{s.key.generation,s.key.run,s.key.position,
        r::archive_bytes-r::header_bytes,r::exact_past,r::encoded_matrix};
    for(std::size_t i=0;i<u.size();++i)need(get<std::uint64_t>(b,48+8*i)==u[i],"wrong accepted endpoint or lengths");
    need(is_pin(b,96,s.key.model)&&is_pin(b,128,sha(b.subspan(r::header_bytes)))&&
        is_pin(b,160,s.source)&&is_pin(b,192,s.trajectory)&&
        std::all_of(b.begin()+224,b.begin()+256,[](auto x){return !x;}),"wrong authority, payload pin or reserved header");
    auto past=b.subspan(r::header_bytes,r::exact_past);
    past_values(past);
    return past;
}
inline Bytes decode(View b,const Subject& s,const r::Pin& expected_archive,
                    const r::Pin& expected_past,Digest sha){
    const auto past=validate_frame(b,s,expected_archive,sha);
    need(nonzero(expected_past)&&sha(past)==expected_past,"archive B.past differs from independently accepted source");
    Bytes dense(r::dense_bytes);
    std::copy(past.begin(),past.end(),dense.begin());
    std::size_t at=r::header_bytes+r::exact_past;
    for(std::size_t h=0;h<H;++h){
        const auto scale=get_double(b,at);
        need(scale>0,"nonpositive archive scale");
        std::array<double,D> scales{};
        for(auto& x:scales){x=get_double(b,at);need(x>0,"nonpositive row scale");}
        std::array<std::array<double,D>,2> left{},right{};
        for(auto* f:{&left,&right})for(auto& row:*f)for(auto& x:row)x=get_double(b,at);
        for(std::size_t k=0;k<D;++k)for(std::size_t v=0;v<D;++v){
            const int raw=b[at++];
            need(raw!=128,"reserved -128 residual code");
            const int code=raw<128?raw:raw-256;
            double x=(static_cast<double>(code)*scale)*scales[k];
            for(std::size_t j=0;j<2;++j)x+=left[j][k]*right[j][v];
            need(std::isfinite(x)&&std::abs(x)<=std::numeric_limits<float>::max(),"nonfinite decoded native component");
            put(dense,r::exact_past+4*(h*D*D+v*D+k),std::bit_cast<std::uint32_t>(static_cast<float>(x)));
        }
    }
    need(at==b.size(),"archive trailing bytes");
    return dense;
}
inline Bytes decode(View b,const Subject& s,const r::Pin& expected_archive,View expected_past,Digest sha){
    need(sha&&expected_past.size()==r::exact_past,"wrong exact past authority");
    return decode(b,s,expected_archive,sha(expected_past),sha);
}

} // namespace herd::leapquant::sage::probe::cold_archive
