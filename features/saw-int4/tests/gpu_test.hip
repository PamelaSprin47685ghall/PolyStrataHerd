#include "saw/attention.hpp"
#include "saw/gpu.hpp"
#include "saw/value_precision_diagnostic.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace s = herd::saw;
namespace g = s::gpu;

void check(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
struct Stream {
    hipStream_t stream{};
    Stream() { check(hipStreamCreate(&stream)); }
    ~Stream() { if (stream) (void)hipStreamDestroy(stream); }
};
template<class T> struct Device {
    T* ptr{};
    Device(std::size_t n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~Device() { if (ptr) (void)hipFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& x) {
        check(hipMemcpy(ptr, x.data(), x.size()*sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get(std::size_t n) {
        std::vector<T> x(n);
        check(hipMemcpy(x.data(), ptr, n*sizeof(T), hipMemcpyDeviceToHost));
        return x;
    }
};
void check_span(hipStream_t stream) {
    constexpr std::size_t d = g::channels, b = g::code_bytes;
    constexpr std::size_t nr = 6, nk = 3, nq = 6, group = nq / nk, heads = nk * nr;
    Device<float> queries(nr*nq*d), span(nr*nq*d), scalar(nr*nq*d);
    Device<std::uint8_t> kc(heads*b), vc(heads*b);
    Device<std::uint16_t> ks(heads), vs(heads);
    Device<g::Status> span_status(nr*nq), scalar_status(nr*nq);
    const auto code = [](int sample) { return static_cast<unsigned>(sample < 0 ? 16+sample : sample); };
    std::vector<std::uint8_t> host_k(heads*b), host_v(heads*b);
    std::vector<float> host_q(nr*nq*d);
    std::array<g::ConstRows,nk> keys{}, values{};
    for (std::size_t h=0; h<nk; ++h) {
        for (std::size_t t=0;t<nr;++t)
            for (std::size_t i=0;i<b;++i) {
                const auto j = (h*nr+t)*b+i;
                const int k = static_cast<int>((i*5+t+3*h)%15)-7;
                const int v = static_cast<int>((i*3+2*t+5*h)%15)-7;
                host_k[j] = code(k) | (code(v) << 4);
                host_v[j] = code(v) | (code(k) << 4);
            }
        keys[h] = {kc.ptr+h*nr*b,ks.ptr+h*nr,nr};
        values[h] = {vc.ptr+h*nr*b,vs.ptr+h*nr,nr};
    }
    for (std::size_t index=0; index<host_q.size(); ++index)
        host_q[index] = (static_cast<int>((index*7 + index/d)%61)-29)*0.03125f;
    queries.put(host_q);
    kc.put(host_k);
    vc.put(host_v);
    ks.put(std::vector<std::uint16_t>(heads,0x3400)); // .25
    vs.put(std::vector<std::uint16_t>(heads,0x3000)); // .125
    const auto run = [&](std::size_t start, std::size_t count, bool rotate) {
        const std::size_t rows = count*nq;
        check(g::attend_span(queries.ptr+start*nq*d,keys.data(),values.data(),nk,nq,start,count,
                             rotate,span.ptr,span_status.ptr,stream));
        for (std::size_t t=0;t<count;++t)
            for (std::size_t h=0;h<nq;++h) {
                const auto slot=t*nq+h;
                check(g::attend(queries.ptr+((start+t)*nq+h)*d,keys[h/group],values[h/group],
                                start+t+1,rotate,scalar.ptr+slot*d,scalar_status.ptr+slot,stream));
            }
        check(hipStreamSynchronize(stream));
        const auto sa = span_status.get(rows), sb = scalar_status.get(rows);
        require(sa == sb,"span status differs from scalar");
        const auto a=span.get(rows*d), bb=scalar.get(rows*d);
        for (std::size_t i=0;i<rows;++i)
            if (sa[i] == g::Status::ok)
                require(std::memcmp(a.data()+i*d,bb.data()+i*d,d*sizeof(float)) == 0,
                        "span differs bitwise from scalar");
        return sa;
    };
    for (bool rotate : {false,true}) {
        for (const auto slice : {std::array<std::size_t,2>{0,2}, {2,3}, {5,1}})
            for (const auto status : run(slice[0],slice[1],rotate))
                require(status == g::Status::ok,"unexpected span status");
    }

    // One corrupt physical cache row is invisible to earlier queries and to
    // other head groups. Its affected CTAs report synchronously checked status.
    host_v[(2*nr+4)*b]=0x08;
    vc.put(host_v);
    const auto status=run(3,3,false);
    for (std::size_t t=0;t<3;++t)
        for (std::size_t h=0;h<nq;++h)
            require(status[t*nq+h] == ((t>=1 && h/group==2) ? g::Status::invalid_packed : g::Status::ok),
                    "invalid packed row leaked into a different prefix/group");

    const auto invalid = [&](const g::ConstRows* k, const g::ConstRows* v, std::size_t physical,
                             std::size_t query_heads, std::size_t start, std::size_t count,
                             float* output) {
        require(g::attend_span(queries.ptr,k,v,physical,query_heads,start,count,
                               false,output,span_status.ptr,stream) == hipErrorInvalidValue,
                "invalid span should fail before launch");
    };
    const auto limit=std::numeric_limits<std::size_t>::max();
    invalid(nullptr,values.data(),nk,nq,0,1,span.ptr);
    invalid(keys.data(),values.data(),0,nq,0,1,span.ptr);
    invalid(keys.data(),values.data(),g::attend_span_max_kv_heads+1,nq,0,1,span.ptr);
    invalid(keys.data(),values.data(),nk,nq-1,0,1,span.ptr);
    invalid(keys.data(),values.data(),nk,nq,0,0,span.ptr);
    invalid(keys.data(),values.data(),nk,nq,limit,1,span.ptr);
    invalid(keys.data(),values.data(),nk,nq,0,limit,span.ptr);
    invalid(keys.data(),values.data(),nk,nq,nr,1,span.ptr);
    invalid(keys.data(),values.data(),nk,nq,0,1,queries.ptr);
    const auto short_cache=values[1];
    values[1].count=2;
    invalid(keys.data(),values.data(),nk,nq,2,1,span.ptr);
    values[1]=short_cache;
    require(span_status.get(status.size()) == status,"invalid span changed output status");
}

void check_q8_values(hipStream_t stream) {
    constexpr std::size_t d = g::channels, b = g::code_bytes;
    constexpr std::size_t n = 4, nk = 2, nq = 6, per = nq / nk;
    constexpr std::size_t code_stride = nk*d, scale_stride = code_stride/32;
    Device<float> queries(n*nq*d), output(n*nq*d);
    Device<std::uint8_t> kc(n*nk*b);
    Device<std::int8_t> vc(n*code_stride);
    Device<std::uint16_t> ks(n*nk), vs(n*scale_stride);
    Device<g::Status> statuses(n*nq);
    std::array<g::ConstRows,nk> keys{};
    std::array<s::diagnostic::PolyQ8ValueHead,nk> values{};
    std::vector<float> host_q(n*nq*d);
    std::vector<std::uint8_t> hkc(n*nk*b);
    std::vector<std::uint16_t> hks(n*nk);
    std::vector<std::int8_t> hvc(n*code_stride);
    std::vector<std::uint16_t> hvs(n*scale_stride);
    s::diagnostic::KeyHeads oracle_k(nk);
    s::diagnostic::ValueHeads oracle_v(nk);
    for (std::size_t j=0;j<host_q.size();++j)
        host_q[j] = static_cast<float>(static_cast<int>((j*3+j/d)%19)-9)/32.f;
    for (std::size_t h=0;h<nk;++h) {
        keys[h]={kc.ptr+h*n*b,ks.ptr+h*n,n};
        values[h]={vc.ptr+h*d,vs.ptr+h*(d/32),code_stride,scale_stride,n};
        for (std::size_t t=0;t<n;++t) {
            std::vector<double> rotated_k(d);
            for (std::size_t c=0;c<d;++c)
                rotated_k[c] = c == 0 ? 7. : (static_cast<int>((c*7+h*5+t*3)%13)-6);
            const auto k=s::encode(rotated_k,{},s::Domain::rotated_post_rope);
            std::memcpy(hkc.data()+(h*n+t)*b,k.codes.data(),b);
            hks[h*n+t] = k.scales[0] | unsigned(k.scales[1]) << 8;
            oracle_k[h].push_back(k);
            std::vector<std::int8_t> codes(d);
            std::vector<std::uint16_t> scales(d/32);
            for (std::size_t c=0;c<d;++c)
                codes[c] = static_cast<int>((c*3+t*9+h*52)%99)-49;
            for (std::size_t c=0;c<scales.size();++c)
                scales[c] = c == 0 ? 0 : (c == 1 ? 1 : (h == 0 ? 0x2c00u : 0x2800u));
            std::memcpy(hvc.data()+t*code_stride+h*d,codes.data(),d);
            std::memcpy(hvs.data()+t*scale_stride+h*(d/32),scales.data(),scales.size()*sizeof(scales[0]));
            oracle_v[h].push_back(s::diagnostic::decode_poly_q8_v(codes,scales));
        }
    }
    queries.put(host_q); kc.put(hkc); ks.put(hks); vc.put(hvc); vs.put(hvs);
    const auto run = [&](std::size_t start,std::size_t count) {
        check(g::attend_span_s4_q8_v(queries.ptr+start*nq*d,keys.data(),values.data(),
                                     nk,nq,start,count,output.ptr,statuses.ptr,stream));
        check(hipStreamSynchronize(stream));
        return statuses.get(count*nq);
    };
    for (const auto slice : {std::array<std::size_t,2>{0,2}, {1,3}, {3,1}}) {
        const auto status=run(slice[0],slice[1]);
        const auto actual=output.get(slice[1]*nq*d);
        for (std::size_t t=0;t<slice[1];++t) for (std::size_t h=0;h<nq;++h) {
            const auto pos=slice[0]+t, source=(pos*nq+h)*d;
            const std::vector<double> q(host_q.begin()+source,host_q.begin()+source+d);
            const auto expected=s::diagnostic::attend_s4_dense_v(
                q,oracle_k[h/per],oracle_v[h/per],{0,1,2,3},pos);
            require(status[t*nq+h] == g::Status::ok,"hybrid attention status");
            for (std::size_t c=0;c<d;++c)
                require(std::abs(actual[(t*nq+h)*d+c]-expected[c]) < 2e-5,"strided Q8 V attention mismatch");
        }
    }
    // Future reserved code and nonfinite scale affect only their own group
    // once that absolute row is included.
    hvc[3*code_stride+d+2]=-128;
    hvs[2*scale_stride+3]=0x7e00;
    vc.put(hvc); vs.put(hvs);
    const auto status=run(1,3);
    for (std::size_t t=0;t<3;++t) for (std::size_t h=0;h<nq;++h) {
        const bool bad=(t>=1 && h/per==0) || (t>=2 && h/per==1);
        require(status[t*nq+h] == (bad ? g::Status::invalid_packed : g::Status::ok),
                "hybrid malformed value escaped its physical head or causal prefix");
    }
    const auto original=values[0];
    const auto reserved=[&] {
        require(g::attend_span_s4_q8_v(queries.ptr,keys.data(),values.data(),
                                      nk,nq,1,1,output.ptr,statuses.ptr,stream) == hipErrorInvalidValue,
                "malformed Q8 stride or capacity should fail before launch");
        values[0]=original;
    };
    values[0].rows=1; reserved();
    values[0].code_row_stride=d-1; reserved();
    values[0].scale_row_stride=d/32-1; reserved();
    values[0].code_row_stride=std::numeric_limits<std::size_t>::max(); reserved();
    values[0].scale_row_stride=std::numeric_limits<std::size_t>::max(); reserved();
    values[0].codes=reinterpret_cast<const std::int8_t*>(output.ptr); reserved();
    require(statuses.get(status.size()) == status,"invalid hybrid launch modified status");

    // 513-wide rows give the final lane iteration independent coverage.
    constexpr std::size_t wider=513;
    Device<float> projected(3*wider);
    std::vector<float> projected_host(3*wider,0.5f);
    projected_host[2*wider-1]=std::numeric_limits<float>::quiet_NaN();
    projected_host[2*wider+256]=std::numeric_limits<float>::infinity();
    projected.put(projected_host);
    check(g::validate_finite_rows(projected.ptr,3,wider,statuses.ptr,stream));
    check(hipStreamSynchronize(stream));
    const auto finite=statuses.get(3);
    require(finite[0] == g::Status::ok && finite[1] == g::Status::nonfinite_input &&
            finite[2] == g::Status::nonfinite_input,"finite V preflight failed");
    require(g::validate_finite_rows(projected.ptr,3,0,statuses.ptr,stream) == hipErrorInvalidValue,
            "finite V preflight accepted empty width");
    require(g::validate_finite_rows(projected.ptr,3,std::numeric_limits<std::size_t>::max(),
                                   statuses.ptr,stream) == hipErrorInvalidValue,
            "finite V preflight accepted row extent overflow");
}

void check_q8_q8(hipStream_t stream) {
    constexpr std::size_t d = g::channels;
    constexpr std::size_t n = 5, nk = 2, nq = 6, per = nq/nk;
    constexpr std::size_t rs = nk*d, ss = rs/32;
    Device<float> query(n*nq*d), output(n*nq*d);
    Device<std::int8_t> kc(n*rs), vc(n*rs);
    Device<std::uint16_t> ks(n*ss), vs(n*ss);
    Device<g::Status> statuses(n*nq);
    std::array<s::diagnostic::PolyQ8Head,nk> k{},v{};
    std::vector<float> host_q(n*nq*d);
    std::vector<std::int8_t> hkc(n*rs),hvc(n*rs);
    std::vector<std::uint16_t> hks(n*ss),hvs(n*ss);
    for (std::size_t j=0;j<host_q.size();++j)
        host_q[j] = static_cast<float>(static_cast<int>((11*j+j/5+9*(j/d))%61)-30)/16.f;
    for (std::size_t t=0;t<n;++t) for (std::size_t h=0;h<nk;++h) {
        for (std::size_t c=0;c<d;++c) {
            hkc[t*rs+h*d+c] = static_cast<int>((c*7+(c/16)*3+t*23+h*51)%235)-117;
            hvc[t*rs+h*d+c] = static_cast<int>((c*13+(c/16)*7+t*67+h*15)%199)-99;
        }
        for (std::size_t c=0;c<d/32;++c) {
            // Known binary powers, except legitimate zero/subnormal scales.
            const std::array<std::uint16_t,5> scale_bits{0,1,0x2800u,0x3000u,0x3800u};
            hks[t*ss+h*d/32+c] = scale_bits[(c+t+h*2)%scale_bits.size()];
            hvs[t*ss+h*d/32+c] = scale_bits[(c*3+t+h)%scale_bits.size()];
        }
    }
    for (std::size_t h=0;h<nk;++h) {
        k[h]={kc.ptr+h*d,ks.ptr+h*d/32,rs,ss,n};
        v[h]={vc.ptr+h*d,vs.ptr+h*d/32,rs,ss,n};
    }
    query.put(host_q); kc.put(hkc); vc.put(hvc); ks.put(hks); vs.put(hvs);
    const auto run = [&](std::size_t start,std::size_t count) {
        check(g::attend_span_q8_q8(query.ptr+start*nq*d,k.data(),v.data(),
                                   nk,nq,start,count,output.ptr,statuses.ptr,stream));
        check(hipStreamSynchronize(stream));
        return statuses.get(count*nq);
    };
    const auto decoded = [&](bool key,std::size_t row,std::size_t head,std::size_t ch) {
        const auto ci = row*rs+head*d+ch;
        const auto si = row*ss+head*d/32+ch/32;
        const auto scale = [](std::uint16_t bits) {
            switch (bits) {
            case 0: return 0.0;
            case 1: return std::ldexp(1.0,-24);
            case 0x2800: return 0.03125;
            case 0x3000: return 0.125;
            case 0x3800: return 0.5;
            default: throw std::runtime_error("unknown packed fixture scale");
            }
        };
        return (key ? hkc[ci] : hvc[ci])*scale(key ? hks[si] : hvs[si]);
    };
    for (const auto slice : {std::array<std::size_t,2>{0,2}, {1,4}, {3,1}}) {
        const auto status=run(slice[0],slice[1]);
        const auto actual=output.get(slice[1]*nq*d);
        for (std::size_t t=0;t<slice[1];++t) for (std::size_t h=0;h<nq;++h) {
            const auto pos=slice[0]+t, slot=t*nq+h, source=(pos*nq+h)*d;
            require(status[slot] == g::Status::ok,"Q8/Q8 status");
            // Separate FP64 dense logits + two-pass softmax, original Q.
            std::array<double,n> scores{};
            double maximum=-std::numeric_limits<double>::infinity();
            for (std::size_t p=0;p<=pos;++p) {
                for (std::size_t j=0;j<d;++j)
                    scores[p] += host_q[source+j]*decoded(true,p,h/per,j);
                scores[p] /= 16.;
                maximum=std::max(maximum,scores[p]);
            }
            double denominator=0.;
            for (std::size_t p=0;p<=pos;++p) {
                scores[p]=std::exp(scores[p]-maximum);
                denominator+=scores[p];
            }
            for (std::size_t j=0;j<d;++j) {
                double expected=0.;
                for (std::size_t p=0;p<=pos;++p)
                    expected+=scores[p]*decoded(false,p,h/per,j);
                expected/=denominator;
                require(std::abs(actual[slot*d+j]-expected) < 6e-5,
                        "Q8/Q8 differs from unrotated FP64 dense oracle");
            }
        }
    }
    hks[4*ss+d/32]=0x7c00u;  // corrupt K, second group, last row
    hvc[3*rs+8]=-128;        // corrupt V, first group, penultimate row
    ks.put(hks); vc.put(hvc);
    const auto status=run(2,3);
    for (std::size_t t=0;t<3;++t) for (std::size_t h=0;h<nq;++h) {
        const bool bad = (h/per==0 && t>=1) || (h/per==1 && t>=2);
        require(status[t*nq+h] == (bad ? g::Status::invalid_packed : g::Status::ok),
                "Q8/Q8 corruption crossed causal support or head");
    }
    // Geometry on both descriptors must fail before any kernel is enqueued.
    k[0].code_row_stride=d-1;
    require(g::attend_span_q8_q8(query.ptr,k.data(),v.data(),
                                nk,nq,0,1,output.ptr,statuses.ptr,stream) == hipErrorInvalidValue,
            "Q8/Q8 accepted wrong key row stride");
    k[0].code_row_stride=rs;
    v[1].rows=1;
    require(g::attend_span_q8_q8(query.ptr,k.data(),v.data(),
                                nk,nq,1,1,output.ptr,statuses.ptr,stream) == hipErrorInvalidValue,
            "Q8/Q8 accepted wrong value extent");
    v[1].rows=n;
    require(statuses.get(status.size()) == status,"invalid Q8/Q8 launch changed statuses");
    host_q[0]=std::numeric_limits<float>::quiet_NaN();
    query.put(host_q);
    const auto q_status=run(0,1);
    for (std::size_t h=0;h<nq;++h)
        require(q_status[h] == (h==0 ? g::Status::nonfinite_input : g::Status::ok),
                "Q8/Q8 did not isolate nonfinite query");
}

int main() {
    try {
        constexpr std::size_t n = 5, d = g::channels, b = g::code_bytes;
        Stream stream;
        Device<float> source(n*d), vals(n*d), query(d), decoded(n*d), out(d);
        Device<std::uint8_t> kc(n*b), vc(n*b);
        Device<std::uint16_t> ks(n), vs(n);
        Device<g::Status> status(n);
        std::vector<float> packed_k(n*d), packed_v(n*d), q(d);
        std::vector<s::PackedRow> pk,pv;
        for (std::size_t j = 0; j < n; ++j) {
            std::vector<double> kr(d), vr(d);
            for (std::size_t i = 0; i < d; ++i) {
                int sign_k = (i + j) % 2 ? -1 : 1;
                int sign_v = (i + j + (i / 16)) % 2 ? 1 : -1;
                kr[i] = j == 1 ? 0. : sign_k * static_cast<double>((i*7+j*5)%41) / 16.;
                vr[i] = j == 2 ? 1e-10 : sign_v * static_cast<double>((i*5+j*11)%31) / 32.;
                packed_k[j*d+i] = static_cast<float>(kr[i]);
                packed_v[j*d+i] = static_cast<float>(vr[i]);
                kr[i] = packed_k[j*d+i]; vr[i] = packed_v[j*d+i];
                q[i] = static_cast<float>(static_cast<int>((i*3)%23)-11) / 32.f;
            }
            pk.push_back(s::encode_key(kr, {}));
            pv.push_back(s::encode_value(vr, {}, true));
        }
        source.put(packed_k);
        vals.put(packed_v);
        query.put(q);
        const g::Rows k{kc.ptr,ks.ptr,n}, v{vc.ptr,vs.ptr,n};
        const g::ConstRows ck{kc.ptr,ks.ptr,n}, cv{vc.ptr,vs.ptr,n};
        auto sync = [&] { check(hipStreamSynchronize(stream.stream)); };
        check(g::encode(source.ptr,k,true,status.ptr,stream.stream));
        sync();
        for (auto s0 : status.get(n)) require(s0 == g::Status::ok,"K encode status");
        check(g::encode(vals.ptr,v,true,status.ptr,stream.stream));
        sync();
        for (auto s0 : status.get(n)) require(s0 == g::Status::ok,"V encode status");
        auto compare = [&](Device<std::uint8_t>& dc,Device<std::uint16_t>& ds,const auto& expected) {
            auto hc = dc.get(n*b); auto hs = ds.get(n);
            for (std::size_t j=0;j<n;++j) {
                require(hs[j] == (expected[j].scales[0] | unsigned(expected[j].scales[1]) << 8),
                        "FP16 stored scale mismatch");
                for (std::size_t i=0;i<b;++i)
                    require(hc[j*b+i] == expected[j].codes[i], "packed nibble mismatch");
            }
        };
        compare(kc,ks,pk);
        compare(vc,vs,pv);
        check(g::decode(ck,decoded.ptr,false,status.ptr,stream.stream));
        sync();
        for (auto s0 : status.get(n)) require(s0 == g::Status::ok,"decode status");
        auto unpacked = decoded.get(n*d);
        for (std::size_t j=0;j<n;++j) {
            const auto native = s::decode(pk[j]);
            for (std::size_t i=0;i<d;++i) require(unpacked[j*d+i] == native[i], "decode mismatch");
        }
        check(g::attend(query.ptr,ck,cv,4,true,out.ptr,status.ptr,stream.stream));
        sync();
        require(status.get(1)[0] == g::Status::ok,"attention status");
        const auto expected = s::attention(std::vector<double>(q.begin(),q.end()),pk,pv,{0,1,2,3,4},3,2);
        const auto actual = out.get(d);
        for (std::size_t i=0;i<d;++i)
            require(std::abs(actual[i]-expected[i]) < 2e-5,"attention mismatch");
        check(g::attend(query.ptr,ck,cv,0,true,out.ptr,status.ptr,stream.stream));
        sync();
        require(status.get(1)[0] == g::Status::no_visible_key, "empty support status");
        require(g::attend(query.ptr,ck,cv,n+1,true,out.ptr,status.ptr,stream.stream) == hipErrorInvalidValue,
                "out-of-bounds support should fail before launch");
        auto corrupt = kc.get(n*b);
        corrupt[0] = 8;
        kc.put(corrupt);
        check(g::decode(ck,decoded.ptr,false,status.ptr,stream.stream));
        sync();
        require(status.get(n)[0] == g::Status::invalid_packed,"reserved code status");
        packed_k[0] = std::numeric_limits<float>::quiet_NaN();
        packed_k[d] = 1e10f;
        source.put(packed_k);
        check(g::encode(source.ptr,k,true,status.ptr,stream.stream));
        sync();
        const auto invalid = status.get(n);
        require(invalid[0] == g::Status::nonfinite_input && invalid[1] == g::Status::scale_overflow,
                "bad input or scale status");
        // Exact RNE endpoints in the unrotated path, including adjacent
        // FP32 inputs on each side of an FP16 scale tie.
        std::vector<float> limits(n*d);
        const float midpoint = 7.f * (1.f + 1.f / 2048.f);
        limits[0] = -7.f; limits[1] = 7.f;
        limits[2] = -.5f; limits[3] = 1.5f;
        limits[4] = -2.5f; limits[5] = -3.5f;
        limits[d] = midpoint;
        limits[2*d] = std::nextafter(midpoint, 0.f);
        limits[3*d] = std::nextafter(midpoint, std::numeric_limits<float>::infinity());
        limits[4*d] = 7.f * 65520.f;
        vals.put(limits);
        check(g::encode(vals.ptr,v,false,status.ptr,stream.stream));
        sync();
        const auto ties = status.get(n);
        const auto tie_codes = vc.get(n*b);
        const auto tie_scales = vs.get(n);
        require(ties[0] == g::Status::ok && ties[1] == g::Status::ok &&
                ties[2] == g::Status::ok && ties[3] == g::Status::ok &&
                ties[4] == g::Status::scale_overflow, "endpoint statuses");
        require(tie_codes[0] == 0x79 && tie_codes[1] == 0x20 && tie_codes[2] == 0xce &&
                tie_scales[0] == 0x3c00 && tie_scales[1] == 0x3c00 &&
                tie_scales[2] == 0x3c00 && tie_scales[3] == 0x3c01, "FP16/nibble RNE");
        check_span(stream.stream);
        check_q8_values(stream.stream);
        check_q8_q8(stream.stream);
        std::cout << "PASS HIP SAW S4 bytes, causal scalar/span/GQA parity, Q8 V and Q8/Q8 diagnostics, and negative contracts\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
