#include "../src/history.hpp"
#include "../src/policy.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

using namespace herd::batch_copy;

struct Result { int rounds, bonus, skew, full_share, drafts; };

static Result simulate(const std::vector<std::vector<int32_t>>& input, const std::vector<int>& prompt,
                       int width, int lead_cap, bool cohort_policy = false) {
    const int n = int(input.size());
    const int row_capacity = draft_row_capacity(n, 16, 16, n == 4 ? 10 : n == 6 ? 14 : 16, true);
    std::vector<History> history;
    std::array<Proposal, 8> proposals{};
    std::array<int, 8> pos{}, finish{};
    for (int i = 0; i < n; ++i) {
        history.emplace_back(width, 64, input[i].size() + 1024);
        history.back().append(input[i].data(), prompt[i]);
        pos[i] = prompt[i]; // the first generated ID is the known post-admission anchor
    }
    int rounds = 0, bonus = 0, active = n, full_tokens = 0, tokens = 0, drafts = 0;
    while (active) {
        ++rounds;
        std::array<int, 8> indices, available, assigned;
        std::array<long long, 8> produced, remaining;
        for (int i = 0, j = 0; i < n; ++i) if (!finish[i]) {
            indices[j] = i;
            produced[j] = pos[i] - prompt[i] + 1;
            remaining[j++] = int(input[i].size()) - pos[i] - 1;
        }
        const auto floor = *std::min_element(produced.begin(), produced.begin() + active);
        for (int j = 0; j < active; ++j) {
            const int i = indices[j];
            auto& p = proposals[i];
            const int limit = draft_output_room(remaining[j], width);
            if (limit <= 0 || !pair_fits(pos[i], 524288)) p.clear();
            else if (!p.pending()) {
                p.begin = 0;
                p.end = history[i].propose_after(input[i].data() + pos[i], 1, limit, p.ids.data());
            }
            available[j] = draft_room(pos[i], 524288, p.end - p.begin);
            if (lead_cap >= 0 && produced[j] - floor >= lead_cap) available[j] = std::min(available[j], 1);
        }
        if (cohort_policy)
            schedule_cohort_drafts(available.data(), produced.data(), remaining.data(), active,
                                   row_capacity - active, true, true, assigned.data());
        else
            allocate_drafts(available.data(), produced.data(), active,
                            std::min(8, row_capacity - active), width, assigned.data());
        const int round_slots = active;
        for (int j = 0; j < round_slots; ++j) {
            const int i = indices[j];
            history[i].append(input[i].data() + pos[i], 1);
            const int kept = accept_chain(proposals[i], assigned[j],
                [&](int) { return input[i][pos[i] + 1]; },
                [&](int32_t) { ++pos[i]; return pos[i] + 1 < int(input[i].size()); },
                [&](int32_t id) { history[i].append(&id, 1); });
            if (!assigned[j]) proposals[i].clear();
            if (pos[i] + 1 == int(input[i].size())) { finish[i] = rounds; --active; }
            bonus += kept;
            drafts += assigned[j];
            tokens += 1 + kept;
            if (round_slots == n) full_tokens += 1 + kept;
        }
    }
    const auto mm = std::minmax_element(finish.begin(), finish.begin() + n);
    return {rounds, bonus, *mm.second - *mm.first, 10000 * full_tokens / tokens, drafts};
}

static void append_ids(const std::string& path, std::vector<int32_t>& ids) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("missing corpus stream: " + path);
    for (int32_t id; input >> id;) {
        ids.push_back(id);
        if (input.peek() == ',') input.get();
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    for (const char* cohort : {"A4", "A6", "A8", "WarmB4", "WarmB6", "WarmB8", "ColdB4", "ColdB6", "ColdB8"}) {
        const int n = cohort[std::char_traits<char>::length(cohort) - 1] - '0';
        std::vector<std::vector<int32_t>> inputs(n);
        std::vector<int> prompt;
        for (int i = 0; i < n; ++i) {
            const std::string base = std::string(argv[1]) + '/' + cohort + '-' + std::to_string(i + 1);
            append_ids(base + ".prompt", inputs[i]);
            prompt.push_back(int(inputs[i].size()));
            append_ids(base + ".output", inputs[i]);
            if (int(inputs[i].size()) < prompt.back() + 2) return 4;
        }
        const auto report = [&](const std::string& arm, Result r) {
            std::cout << cohort << ' ' << arm << " rounds=" << r.rounds << " bonus=" << r.bonus
                      << " drafts=" << r.drafts << " skew=" << r.skew << " full_BT=" << r.full_share / 100.0 << "%\n";
        };
        const auto single = simulate(inputs, prompt, 1, -1);
        report("single", single);
        for (int cap : {-1, 16, 24, 32, 48})
            report(cap == -1 ? "none" : std::to_string(cap), simulate(inputs, prompt, 3, cap));
        report("bucket+pace", simulate(inputs, prompt, 3, -1, true));
    }
}
