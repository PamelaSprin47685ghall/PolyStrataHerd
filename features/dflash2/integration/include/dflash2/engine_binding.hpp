#pragma once

#include <atomic>

namespace strata::poly { class Engine; }

namespace herd {
namespace dflash2 {

// One word that carries "the engine exists, and here it is" from the place that
// owns the engine to the entry that needs it.
//
// Why this is a unit of its own: the engine is created on the serving thread
// inside main.cpp, while the lookup entry is reached from a round, and a feature
// translation unit has no constructor that main.cpp would call. Nothing else
// about the engine is cached here, so the binding cannot outlive the engine
// silently with a copied state; it holds a pointer that is published and cleared
// by the same call site that creates and destroys the engine.
class EngineBinding {
public:
    // Publishes the engine, or clears the binding with nullptr. Release so a
    // reader that sees the pointer also sees everything initialized before it.
    void publish(strata::poly::Engine* engine) noexcept {
        engine_.store(engine, std::memory_order_release);
    }

    // Acquire so a round reads a fully constructed engine. A cleared binding is
    // not an error: a process that is shutting down, or one where the publisher
    // never ran, simply has no dr after this point.
    strata::poly::Engine* current() const noexcept {
        return engine_.load(std::memory_order_acquire);
    }

private:
    std::atomic<strata::poly::Engine*> engine_{nullptr};
};

}  // namespace dflash2
}  // namespace herd
