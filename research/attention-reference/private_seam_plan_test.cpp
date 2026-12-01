#include "private_seam_plan.hpp"

#include <iostream>
#include <string_view>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main() {
    using namespace herd::research;
    int a=0, b=0;
    CandidateSeam seams[]{{"unrelated-first", &a, true},
                          {"private-saw", &b, true},
                          {"private-bfla", &b, true}};
    int install_calls=0;
    auto install=[&](const CandidateSeam&) { ++install_calls; };
    auto result=apply(seams, 3, install);
    CHECK(result.status == Check::duplicate_target);
    CHECK(std::string_view(result.first) == "private-saw");
    CHECK(std::string_view(result.second) == "private-bfla");
    CHECK(install_calls == 0);
    seams[1].selected=false;
    CHECK(apply(seams,3,install).status == Check::ok);
    CHECK(install_calls == 2);
    seams[2].resolved=nullptr;
    CHECK(apply(seams,3,install).status == Check::unresolved);
    CHECK(install_calls == 2);
    seams[2].selected=false;
    CHECK(apply(seams,3,install).status == Check::ok);
    CHECK(install_calls == 3);
}
