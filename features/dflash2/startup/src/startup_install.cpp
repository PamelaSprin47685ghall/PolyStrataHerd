// The act of installing, kept apart from the decision to install.
//
// The split is not cosmetic: this translation unit names
// strata::spec::SuffixDrafter::propose, so linking it pulls in the pinned
// engine's own object file. That is the property that makes a missing symbol a
// link error instead of a seam that installs nothing - and it is also why the
// decision unit must not need it. A build that has no engine (a host test of
// the decision) links the decision and nothing else.
#include <dflash2/startup.hpp>

namespace herd::dflash2 {

bool install_planned(DraftSource& source, const StartupPlan& plan, std::string* why) {
    if (!plan.should_install()) {
        if (why != nullptr) *why = refusal_text(plan.refusal);
        return false;
    }
    return install_lookup_seam(source, plan.env.max_rows, why);
}

}  // namespace herd::dflash2
