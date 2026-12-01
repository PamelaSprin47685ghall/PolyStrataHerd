// Two-row CPU dual-Gram proof only. Not an implementation of the active bank.
#include "hachiware/reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace {
constexpr std::size_t width_limit=256;

struct Work {
    std::array<double,4> gram{};
    std::array<double,4> left{}; // left[:,0] and left[:,1], by column
    std::array<double,2> eigen{};
    std::array<double,width_limit> projected{};
};
enum class Status { ok, invalid, zero_rank, ambiguous_rank, indefinite };

Status eig2(Work& w, unsigned want) {
    if (want>2) return Status::invalid;
    if (want==0) return Status::zero_rank;
    const auto a=w.gram[0],b=w.gram[1],d=w.gram[3];
    if (!std::isfinite(a)||!std::isfinite(b)||!std::isfinite(d)||w.gram[2]!=b) return Status::invalid;
    const auto magnitude=std::max({1.,std::abs(a),std::abs(b),std::abs(d)});
    // Fixture slack for these tiny CPU matrices only, not a GPU certificate.
    const auto tol=64.*std::numeric_limits<double>::epsilon()*magnitude;
    const auto gap=std::hypot(a-d,2*b);
    w.eigen={(a+d+gap)/2,(a+d-gap)/2};
    if (!std::isfinite(w.eigen[0]) || !std::isfinite(w.eigen[1])) return Status::invalid;
    if (w.eigen[1]<-tol) return Status::indefinite;
    if (w.eigen[1]<0) w.eigen[1]=0;
    if (w.eigen[0]<=tol) return Status::zero_rank;
    if (want==1 && gap<=tol) return Status::ambiguous_rank;
    if (w.eigen[want-1]<=tol) return Status::zero_rank;
    const auto phi=gap<=tol ? 0. : 0.5*std::atan2(2*b,a-d);
    const auto c=std::cos(phi), s=std::sin(phi);
    w.left={c,s,-s,c};
    return Status::ok;
}

template<std::size_t D>
Status dual_reconstruct(const std::array<double,2*D>& x, unsigned rank, Work& w,
                        std::array<double,2*D>& reconstructed) {
    static_assert(D && D<=width_limit);
    if (rank>2) return Status::invalid;
    if (!rank) return Status::zero_rank;
    double scale=0.;
    for (double v:x) {
        if (!std::isfinite(v)) return Status::invalid;
        scale=std::max(scale,std::abs(v));
    }
    if (!scale) return Status::zero_rank;
    w.gram.fill(0);
    for (std::size_t j=0;j<D;++j) {
        const auto a=x[j]/scale, b=x[D+j]/scale;
        w.gram[0]+=a*a; w.gram[1]+=a*b; w.gram[3]+=b*b;
    }
    w.gram[2]=w.gram[1];
    const auto status=eig2(w,rank);
    if (status!=Status::ok) return status;
    reconstructed.fill(0);
    for (std::size_t k=0;k<rank;++k) {
        for(std::size_t j=0;j<D;++j)
            w.projected[j]=w.left[2*k]*x[j]+w.left[2*k+1]*x[D+j]; // T=U^T X
        for(std::size_t j=0;j<D;++j) {
            reconstructed[j]+=w.left[2*k]*w.projected[j];
            reconstructed[D+j]+=w.left[2*k+1]*w.projected[j];
        }
    }
    return Status::ok;
}
} // namespace

int main() {
    namespace h=herd::hachiware;
    Work work;
    constexpr std::array<double,16> x{3,1,-2,.25,.5,2,0,-1, 1,2,1,-1,.25,0,1,.125};
    std::array<double,16> got{};
    CHECK(dual_reconstruct<8>(x,1,work,got)==Status::ok);
    const h::Matrix small{2,8,{x.begin(),x.end()}};
    const auto existing=h::factorize(small,1); // independent primal/column-side Jacobi
    for(std::size_t row=0;row<2;++row) {
        const auto other=h::reconstruct_head(existing,row,0,8);
        for(std::size_t j=0;j<8;++j) CHECK(std::abs(got[8*row+j]-other[j])<2e-12);
    }
    CHECK(dual_reconstruct<8>(x,2,work,got)==Status::ok);
    for(std::size_t j=0;j<x.size();++j) CHECK(std::abs(x[j]-got[j])<2e-14);

    std::array<double,2*width_limit> full{}, y{};
    for(std::size_t j=0;j<width_limit;++j) {
        // Row 1 is exactly twice row 0. A 256-column rank-one fit is exact.
        full[j]=static_cast<double>(j%17)-8.;
        full[width_limit+j]=2.*full[j];
    }
    CHECK(dual_reconstruct<width_limit>(full,1,work,y)==Status::ok);
    for(std::size_t j=0;j<full.size();++j) CHECK(std::abs(full[j]-y[j])<2e-13);
    CHECK(dual_reconstruct<width_limit>(full,2,work,y)==Status::zero_rank);
    CHECK(dual_reconstruct<width_limit>(full,0,work,y)==Status::zero_rank);
    CHECK(dual_reconstruct<width_limit>({},1,work,y)==Status::zero_rank);
    full[0]=std::numeric_limits<double>::infinity();
    CHECK(dual_reconstruct<width_limit>(full,1,work,y)==Status::invalid);

    const std::array<double,4> tied{1,0,0,1};
    std::array<double,4> u{};
    CHECK(dual_reconstruct<2>(tied,1,work,u)==Status::ambiguous_rank);
    CHECK(dual_reconstruct<2>(tied,2,work,u)==Status::ok && u==tied);
    work.gram={1,0,0,-0.01};
    CHECK(eig2(work,1)==Status::indefinite);
    work.gram={1,0,0,-std::numeric_limits<double>::epsilon()};
    CHECK(eig2(work,1)==Status::ok && work.eigen[1]==0);
    work.gram={1,.1,.2,1};
    CHECK(eig2(work,1)==Status::invalid);

    CHECK(sizeof(Work)==sizeof(double)*(4+4+2+width_limit));
    std::cout << "D256 n2 named_workspace_bytes=" << sizeof(Work)
              << " retained_io_bytes=" << sizeof(full)+sizeof(y)
              << " scratch_excludes_scalar_stack_and_library=" << 1 << '\n';
}
