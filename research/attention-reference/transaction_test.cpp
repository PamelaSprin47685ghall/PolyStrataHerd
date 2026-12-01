#include "hachiware/reference.hpp"
#include "herd_kv/contract.hpp"
#include "leapquant/window.hpp"

#include <cstdlib>
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x << '\n'; return EXIT_FAILURE; } } while (false)

int main() {
    namespace h = herd::hachiware;
    namespace k = herd::kv;
    namespace l = herd::leapquant;
    const k::SeqKey sequence{1, 2, 0};
    k::SequenceLedger ledger(sequence, 1, 512);
    const auto frontier = [&] {
        auto epoch = ledger.epoch();
        return h::CommittedBoundary{sequence.sequence_generation, epoch.revision, epoch.committed};
    };
    const auto bank = [&](std::uint64_t rev, std::uint64_t visible) {
        std::vector<h::TokenId> ids;
        std::vector<double> keys;
        for (std::uint64_t i=0; i<visible; ++i) {
            ids.push_back(static_cast<h::TokenId>(i));
            keys.push_back(static_cast<double>(i));
        }
        return h::ActiveBank{sequence.sequence_generation, rev, visible, {{{3,0}, 1, ids, keys, keys}}};
    };
    // A physical active bank exists only once a real nonempty prefix commits.
    k::Lease prompt{};
    CHECK(ledger.reserve(ledger.epoch(),1,prompt) == k::Status::ok);
    CHECK(ledger.validate(prompt,1) == k::Status::ok);
    CHECK(ledger.commit(prompt,1) == k::Status::ok);
    h::ActiveBanks active(bank(1,1));
    auto before = active.acquire();
    l::Window state(l::Matrix(2,2,{0.,0.,0.,0.}), {2,1,true}, 1);
    const auto token = [](int i) {
        const double p = i + 1.;
        return l::StepInput{.93,.6,{.2,p/8.},{p,-p},{.3,.2}};
    };
    // Simulate seven speculative steps while the window encoding rolls over.
    // Two other consumers must not see any token or refresh state yet.
    k::Lease work{};
    CHECK(ledger.reserve(ledger.epoch(),7,work) == k::Status::ok);
    l::Transaction staged(state,7);
    for (int i=0;i<7;++i) staged.advance(token(i));
    CHECK(!active.publish(before,bank(2,8),frontier()));
    CHECK(ledger.commit(work,3) == k::Status::unvalidated);
    CHECK(ledger.validate(work,7) == k::Status::ok);
    auto accepted = staged.keep(3);
    CHECK(ledger.commit(work,3) == k::Status::ok);
    // A completed device event alone cannot authorize the rejected suffix.
    CHECK(!active.publish(before,bank(2,8),frontier()));
    CHECK(active.publish(before,bank(2,4),frontier()));
    CHECK(!active.publish(before,bank(2,4),frontier()));
    auto current = active.acquire();
    CHECK(before->visible_exclusive==1 && current->heads.at(0).positions.back()==3);
    CHECK(accepted.position()==ledger.epoch().committed);
    CHECK(accepted.boundary_position()==3 && accepted.journal().size()==1);
    for (int i=0;i<3;++i) state.advance(token(i));
    CHECK(accepted.materialize().values()==state.materialize().values());

    k::Lease next{};
    CHECK(ledger.reserve(ledger.epoch(),2,next) == k::Status::ok);
    CHECK(ledger.discard(next,false) == k::Status::ok);
    CHECK(!active.publish(current,bank(3,6),frontier()));
    CHECK(active.acquire()==current && ledger.epoch().committed==4);
    return EXIT_SUCCESS;
}
