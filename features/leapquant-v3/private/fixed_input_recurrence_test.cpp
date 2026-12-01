// Exact dyadic examples for the fixed-input GDN column model.
// Neither a native kernel nor a codec is run by this witness.
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

using V = std::array<double, 2>;
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while (false)

bool finite(V x) { return std::isfinite(x[0]) && std::isfinite(x[1]); }
double dot(V a, V b) { return a[0]*b[0] + a[1]*b[1]; }
V step(V s, V k, double v, double d, double beta) {
    if (!finite(s) || !finite(k) || !std::isfinite(v) ||
        !(0 <= d && d <= 1 && 0 <= beta && beta <= 1) || !(dot(k,k) <= 1))
        throw std::invalid_argument("outside fixed finite GDN witness envelope");
    const double u = beta * (v - d * dot(k,s));
    return {d*s[0] + u*k[0], d*s[1] + u*k[1]};
}
V delta(V a, V b) { return {a[0]-b[0],a[1]-b[1]}; }
V add(V a, V b) { return {a[0]+b[0],a[1]+b[1]}; }
double mag(V a) { return std::hypot(a[0],a[1]); }

template<class Function>
void rejects(Function f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::logic_error("invalid assumptions were accepted");
}

int main() try {
    const V s{2,4};
    const auto axis = [&](V x) { return step(x,{1,0},2,0.5,0.25); };
    REQUIRE((axis(s) == V{1.25,2}));
    REQUIRE((delta(axis({4,6}),axis(s)) == V{0.75,1}));

    const auto oblique = [&](V x) { return step(x,{0.5,0.5},2,0.5,0.25); };
    REQUIRE((oblique(s) == V{1.0625,2.0625}));
    REQUIRE((delta(oblique({4,6}),oblique(s)) == V{0.875,0.875}));
    REQUIRE((delta(oblique({4,2}),oblique(s)) == V{1,-1}));
    REQUIRE((step(s,{0,0},2,0.5,1) == V{1,2}));
    REQUIRE((step(s,{1,0},2,1,1) == V{2,4}));

    const V e0{2,2}, j1{0.25,-0.5}, j2{-0.125,0.25};
    const auto cand1 = add(axis(add(s,e0)),j1);
    const auto cand2 = add(axis(cand1),j2);
    const auto ref2 = axis(axis(s));
    const auto e2 = delta(cand2,ref2);
    REQUIRE((e2 == V{0.25,0.5}));
    REQUIRE(mag(e2) <= .25*mag(e0) + .5*mag(j1) + mag(j2));
    const V q{1,0.5}; // A fixed linear readout, not output normalization/gating.
    REQUIRE(dot(q,e2) == .5);
    REQUIRE(std::abs(dot(q,e2)) <= mag(q)*mag(e2));

    rejects([&] { (void)step(s,{1,1},2,.5,.25); });
    rejects([&] { (void)step(s,{1,0},2,-.5,.25); });
    rejects([&] { (void)step(s,{1,0},2,.5,1.25); });
    rejects([&] { (void)step(s,{1,0},std::numeric_limits<double>::infinity(),.5,.25); });

    // Changed K is not an endpoint injection in the fixed-input experiment.
    REQUIRE(oblique(s) != axis(s));
    std::cout << "PASS fixed-input Leap: parallel, perpendicular, injection, readout, bounds\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "fixed-input Leap: " << e.what() << '\n';
    return 1;
}
