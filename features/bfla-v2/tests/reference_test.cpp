#include "bfla_v2/reference.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace herd::bfla_v2;
constexpr Epoch epoch = 19;

void check(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}
void close(double a, double b, double tolerance = 1e-12) {
    check(std::abs(a-b) <= tolerance, "oracle disagreement");
}
template <typename F>
void rejects(F&& f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid case was accepted");
}

Result direct(Position qpos, const std::vector<double>& q, const std::vector<KeyValue>& rows,
              const Support& support, double scale) {
    // Independent two-pass long double equation; never reads future keys.
    std::vector<long double> score;
    for (const auto& row : rows) {
        if (row.position > qpos) break;
        score.push_back(std::inner_product(q.begin(), q.end(), row.key.begin(), 0.0L) * scale);
    }
    const long double pivot = *std::max_element(score.begin(), score.end());
    const auto width = rows.front().value.size();
    std::vector<long double> weighted(width);
    long double all = 0, chosen = 0;
    for (std::size_t i = 0; i < score.size(); ++i) {
        const auto w = std::exp(score[i] - pivot);
        all += w;
        if (std::find(support.logical_ids.begin(), support.logical_ids.end(),
                      rows[i].position / support.block_size) == support.logical_ids.end()) continue;
        chosen += w;
        for (std::size_t j = 0; j < width; ++j) weighted[j] += w * rows[i].value[j];
    }
    Result out{std::vector<double>(width), static_cast<double>(chosen/all)};
    for (std::size_t j = 0; j < width; ++j) out.value[j] = static_cast<double>(weighted[j]/chosen);
    return out;
}

std::vector<Block> blocks(const std::vector<KeyValue>& rows, std::uint32_t size) {
    std::vector<Block> out;
    for (const auto& row : rows) {
        const auto id = row.position / size;
        if (out.empty() || out.back().logical_id != id)
            out.push_back({id,row.position,row.position,1,epoch});
        else {
            ++out.back().valid_count;
            out.back().max_position = row.position;
        }
    }
    return out;
}

void selection() {
    std::vector<Block> index;
    for (Position i = 0; i < 9; ++i) index.push_back({i,4*i,4*i+3,4,epoch});
    Config cfg{4,.5,0,8,1,0,0};
    const Request req{27,29,128,epoch,CallMode::prefill};
    const std::vector<double> scores{0,10,10,10,10,10,0,0,1e200};
    // ceil(.5 * 8)=4: mandatory sink + 2 tile blocks + lowest tied optional.
    auto p = plan_support(cfg, req, index, scores);
    check(p.visible_blocks == 8 && p.mandatory_blocks == 3, "wrong candidate/mandatory count");
    check(p.logical_ids == std::vector<Position>({0,1,6,7}), "tie order or mandatory support");
    check(p.dense == DenseReason::none, "unexpected dense fallback");

    cfg.max_blocks = 1;
    p = plan_support(cfg, req, index, scores);
    check(p.logical_ids == std::vector<Position>({0,6,7}), "nominal limit discarded mandatory");
    cfg.recent_blocks = 3;
    p = plan_support(cfg, req, index, scores);
    check(p.logical_ids == std::vector<Position>({0,5,6,7}), "recent block omitted");
    cfg.protected_tail_rows = 10;
    auto tail = req;
    tail.prompt_last = 35;
    check(plan_support(cfg, tail, index, scores).logical_ids.size() == 8, "tail not dense");
    check(plan_support(cfg, req, index, scores).logical_ids.size() == 4, "chunk mistaken for tail");
    tail.prompt_last.reset();
    check(plan_support(cfg, tail, index, scores).dense == DenseReason::unknown_prompt_end,
          "unknown prompt end not conservative");
    tail.mode = CallMode::verification;
    check(plan_support(cfg, tail, index, scores).dense == DenseReason::not_prefill,
          "speculative verification misclassified as prefill");

    // Holey history begins at a nonzero absolute position. A current block has
    // no key for the earliest query, so one older key must be retained.
    Config hole_cfg{4,0,0,0,0,0,0};
    const std::vector<Block> sparse{{3,12,15,4,epoch},{6,25,27,3,epoch}};
    p = plan_support(hole_cfg,{20,26,100,epoch,CallMode::prefill},sparse,{0,0});
    check(p.logical_ids == std::vector<Position>({3,6}), "first query lost its only visible block");
    // Position arithmetic is defined at the endpoint of the uint32 domain.
    const auto end = std::numeric_limits<Position>::max();
    Config edge{1,1,0,9,0,0,0};
    const auto last = plan_support(edge,{end,end,end,epoch,CallMode::prefill},{{end,end,end,1,epoch}},{0});
    check(last.logical_ids == std::vector<Position>{end}, "position overflow");

    auto stale = index;
    ++stale[0].epoch;
    rejects([&]{ plan_support(cfg, req, stale, scores); });
    auto broken = index;
    broken[1].valid_count = 5;
    rejects([&]{ plan_support(cfg, req, broken, scores); });
    auto bad_scores = scores;
    bad_scores[2] = std::numeric_limits<double>::quiet_NaN();
    rejects([&]{ plan_support(cfg, req, index, bad_scores); });
    rejects([&]{ plan_support(hole_cfg,{1,26,100,epoch,CallMode::prefill},sparse,{0,0}); });
}

void arithmetic() {
    Config cfg{4,.31,0,64,1,1,0};
    std::vector<KeyValue> rows;
    std::mt19937 gen(20261129);
    std::uniform_real_distribution<double> samples(-1.0, 1.0);
    for (Position p = 16; p < 96; ++p) {
        if ((p >= 28 && p < 32) || p == 61) continue;
        rows.push_back({p,{samples(gen),samples(gen),samples(gen)},{samples(gen),samples(gen)}});
    }
    const auto index = blocks(rows, cfg.block_size);
    std::vector<double> scores(index.size());
    for (auto& score : scores) score = samples(gen);
    const double scale = 1/std::sqrt(3.0);

    for (Position first = 17; first < 90; first += 3) {
        const std::vector<double> query{samples(gen),samples(gen),samples(gen)};
        const Request req{first,first+2,95,epoch,CallMode::prefill};
        const auto sp = plan_support(cfg,req,index,scores);
        const auto dp = plan_support(cfg,{first,first+2,95,epoch,CallMode::verification},index,scores);
        for (Position p = first; p <= first+2; ++p) {
            const auto s = attention_reference(p,query,rows,sp,cfg.block_size,scale,epoch);
            const auto d = attention_reference(p,query,rows,dp,cfg.block_size,scale,epoch);
            const auto expected = direct(p,query,rows,sp,scale);
            close(s.retained_mass,expected.retained_mass);
            close(d.retained_mass,1);
            for (std::size_t j = 0; j < s.value.size(); ++j) close(s.value[j],expected.value[j]);
            const auto distance = std::hypot(s.value[0]-d.value[0],s.value[1]-d.value[1]);
            check(distance <= 2 * (1-s.retained_mass) * std::sqrt(2.0) + 1e-12,
                  "retained-mass deviation bound violated");
        }
    }

    const std::vector<KeyValue> extremes{{0,{10000},{2}},{1,{-10000},{9}},{2,{1e20},{-1e20}}};
    const auto small = blocks(extremes,4);
    const auto one = plan_support(cfg,{0,2,3,epoch,CallMode::prefill},small,{0});
    close(attention_reference(1,{1},extremes,one,4,1,epoch).value[0],2);
    close(attention_reference(0,{1},extremes,one,4,1,epoch).value[0],2);
    rejects([&]{ attention_reference(0,{1},extremes,one,4,1,epoch+1); });
    rejects([&]{ attention_reference(0,{1},extremes,one,2,1,epoch); });
    auto omitted = one;
    omitted.logical_ids = {1};
    rejects([&]{ attention_reference(0,{1},extremes,omitted,4,1,epoch); });
    check(compact_reference({1,2,3,4,2,4,6,8},4,2) == std::vector<double>({-3,-3}),
          "deterministic signed mean projection");
    rejects([&]{ compact_reference({1,2,3},2,1); });
}
}

int main() {
    try {
        selection();
        arithmetic();
        std::cout << "PASS sparse reference: deterministic selection, absolute causality and retained mass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
