// Host-only tests for the capture position rule (src/tap_validate.hpp).
//
// The capture kernel replicates one whole-batch validation in every block and
// relies on two facts for that to be safe:
//   * the rule is a pure function of the launch arguments, so every block
//     computes identical bits (structural: one function, no block input);
//   * a batch the rule accepts occupies pairwise distinct ring slots, so two
//     rows of one launch can never write the same slot.
// The second fact is the one a "cleanup" can silently break — separating the
// bounds check from the span check, or relaxing `< capacity` to `<= capacity`.
// These tests enumerate small batches exhaustively and compare the rule against
// an independent oracle built from the documented contract. No GPU, no HIP
// device, no service: the checked function is the same one the kernel calls.
#include "../src/tap_validate.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using herd::dflash2::detail::tap_batch_error;
using herd::dflash2::kTapBadOrder;
using herd::dflash2::kTapBadPosition;

constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

std::string show(const std::vector<int64_t>& p, int cap) {
    std::string s = "cap=" + std::to_string(cap) + " positions=[";
    for (size_t i = 0; i < p.size(); ++i) {
        if (i) s += ",";
        s += (p[i] == kMax) ? "INT64_MAX" : std::to_string(p[i]);
    }
    return s + "]";
}

// Independent oracle: the documented contract, stated per row and per pair
// rather than as a span between the first and the last row.
struct Oracle {
    bool bad_position = false;
    bool non_increasing = false;
    bool span_over = false;
    bool accepted() const { return !bad_position && !non_increasing && !span_over; }
};

Oracle oracle_of(const std::vector<int64_t>& p, int cap) {
    Oracle o;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i] < 0 || p[i] == kMax) o.bad_position = true;
    for (size_t i = 1; i < p.size(); ++i)
        if (p[i] <= p[i - 1]) o.non_increasing = true;
    // The span rule guards only its own arithmetic: both endpoints must be
    // non-negative and ordered. It does not care whether some other row is an
    // illegal position, so INT64_MAX can be both bits at once. An out-of-order
    // batch needs no span verdict: kTapBadOrder is set by the order test, so
    // the disjunction below is unchanged.
    bool all_non_negative = true;
    for (size_t i = 0; i < p.size(); ++i) all_non_negative = all_non_negative && p[i] >= 0;
    if (all_non_negative && p.size() >= 2 && p.back() > p.front() &&
        uint64_t(p.back() - p.front()) >= uint64_t(cap))
        o.span_over = true;
    return o;
}

void test_exhaustive() {
    const int64_t values[] = {-3, -1, 0, 1, 2, 3, 4, 5, 6, kMax - 1, kMax};
    const int nvalues = int(sizeof(values) / sizeof(values[0]));
    for (int cap = 1; cap <= 5; ++cap) {
        for (int n = 1; n <= 4; ++n) {
            std::vector<int> index(size_t(n), 0);
            for (;;) {
                std::vector<int64_t> p(static_cast<size_t>(n), 0);
                for (int i = 0; i < n; ++i) p[size_t(i)] = values[index[size_t(i)]];
                const uint32_t err = tap_batch_error(p.data(), 1, n, 0, cap);
                const Oracle o = oracle_of(p, cap);

                check(((err & kTapBadPosition) != 0) == o.bad_position,
                      "kTapBadPosition bit " + show(p, cap));
                check(((err & kTapBadOrder) != 0) == (o.non_increasing || o.span_over),
                      "kTapBadOrder bit " + show(p, cap));
                check((err == 0) == o.accepted(), "acceptance equals the contract " + show(p, cap));

                // Safety: an accepted batch must be collision-free in the ring.
                // This is the property the per-block replication depends on.
                if (err == 0) {
                    bool distinct = true;
                    for (int i = 0; i < n && distinct; ++i)
                        for (int j = i + 1; j < n; ++j)
                            if (uint64_t(p[size_t(i)]) % uint64_t(cap) ==
                                uint64_t(p[size_t(j)]) % uint64_t(cap))
                                distinct = false;
                    check(distinct, "accepted batch has distinct slots " + show(p, cap));
                    check(p.front() >= 0 && p.back() < kMax,
                          "accepted batch is non-negative " + show(p, cap));
                    if (n > 1)
                        check(uint64_t(p.back() - p.front()) < uint64_t(cap),
                              "accepted batch fits the ring " + show(p, cap));
                }

                int i = n - 1;
                while (i >= 0 && ++index[size_t(i)] == nvalues) { index[size_t(i)] = 0; --i; }
                if (i < 0) break;
            }
        }
    }
}

// A single row cannot collide with itself, so any representable non-negative
// position is accepted no matter how small the ring is.
void test_single_row_always_accepted() {
    for (int cap = 1; cap <= 4; ++cap)
        for (int64_t p : {int64_t(0), int64_t(1), int64_t(7), int64_t(1) << 40, kMax - 1})
            check(tap_batch_error(&p, 1, 1, 0, cap) == 0,
                  "single row accepted " + show({p}, cap));
    const int64_t bad = kMax;
    check((tap_batch_error(&bad, 1, 1, 0, 4) & kTapBadPosition) != 0,
          "INT64_MAX row is rejected");
}

// The rule reads positions[row * stride] and must ignore the gaps, because the
// engine hands it an interleaved per-sequence positions array.
void test_stride_is_respected() {
    constexpr int stride = 3;
    const std::vector<int64_t> rows = {11, 13, 14};
    std::vector<int64_t> packed(rows.size() * stride, kMax);   // junk in the gaps
    for (size_t i = 0; i < rows.size(); ++i) packed[i * stride] = rows[i];
    const int n = int(rows.size());
    check(tap_batch_error(packed.data(), stride, n, 0, 8) ==
              tap_batch_error(rows.data(), 1, n, 0, 8),
          "strided positions match packed positions");
    check(tap_batch_error(packed.data(), stride, n, 0, 8) == 0, "strided batch is accepted");

    // Junk inside the gap must not be able to set a bit: the packed rule above
    // already proves the gaps are unread, so flipping one gap keeps the verdict.
    const std::vector<int64_t> row_copy = rows;
    std::vector<int64_t> flipped = packed;
    flipped[1] = -1;
    check(tap_batch_error(flipped.data(), stride, n, 0, 8) ==
              tap_batch_error(row_copy.data(), 1, n, 0, 8),
          "a negative gap value is ignored");
}

// positions == nullptr means position + row; the host path must agree with the
// device path fed the same expansion.
void test_host_position_matches_device_array() {
    for (int cap = 1; cap <= 6; ++cap)
        for (int n = 1; n <= 4; ++n)
            for (int64_t base : {int64_t(0), int64_t(2), int64_t(5)}) {
                std::vector<int64_t> expanded(static_cast<size_t>(n), 0);
                for (int i = 0; i < n; ++i) expanded[size_t(i)] = base + i;
                check(tap_batch_error(nullptr, 1, n, base, cap) ==
                          tap_batch_error(expanded.data(), 1, n, base, cap),
                      "host position matches expanded array " +
                          show(expanded, cap));
            }
    // The host path's own limits: an overflowing expansion is rejected by the
    // caller, and the rule agrees about the rows that cannot be represented.
    const int64_t near = kMax - 2;
    check((tap_batch_error(nullptr, 1, 3, near, 4) & kTapBadPosition) != 0,
          "host expansion reaching INT64_MAX is rejected");
}

} // namespace

int main() {
    test_exhaustive();
    std::printf("exhaustive rule: %s\n", g_failures ? "FAILED" : "ok");
    test_single_row_always_accepted();
    test_stride_is_respected();
    test_host_position_matches_device_array();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        std::fprintf(stderr, "dflash2 tap validation tests FAILED\n");
        return 1;
    }
    std::printf("dflash2 tap validation tests passed\n");
    return 0;
}
