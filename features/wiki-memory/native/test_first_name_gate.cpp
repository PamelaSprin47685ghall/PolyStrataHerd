#include "first_name_gate.hpp"

#include <cassert>
#include <string_view>

using herd::wiki::FirstNameGate;

int main() {
    // All byte split positions exercise tokens which span the markup,
    // constrained name, closing delimiter and unconstrained arguments.
    constexpr std::string_view good = "answer\n<tool_call>\n<function=wiki__replace>\nargument";
    for (std::size_t i = 0; i <= good.size(); ++i) {
        FirstNameGate g;
        assert(g.advance(good.substr(0, i)));
        assert(g.advance(good.substr(i)));
        assert(g.complete());
        assert(g.allows("<tool_call><function=ordinary_external>"));
    }
    FirstNameGate gate;
    assert(gate.advance("first text\n<tool"));
    assert(gate.advance("_call>\t<function="));
    assert(gate.in_name());
    assert(!gate.allows("real_external>"));
    assert(!gate.allows("wiki__read>"));
    assert(!gate.allows("wiki__kee>"));
    assert(!gate.allows("wiki__keep_extra>"));
    assert(gate.advance("wiki__ke"));
    assert(!gate.advance("X"));
    assert(gate.advance("ep>"));
    assert(gate.complete());
    assert(!gate.tool_closed());
    assert(gate.advance("argument</function></tool"));
    assert(gate.advance("_call>"));
    assert(gate.tool_closed());

    FirstNameGate whole;
    assert(!whole.allows("text<tool_call><function=other>"));
    assert(whole.advance("ordinary <function=not_a_wrapped_call> in prose"));
    assert(!whole.complete());
    assert(whole.advance("<tool_call>\n<tool_call><function=wiki__delete>"));
    assert(whole.complete());
}
