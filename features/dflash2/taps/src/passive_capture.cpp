#include <dflash2/passive_capture.hpp>

#include <stdexcept>

namespace herd::dflash2 {

PassiveCapture::PassiveCapture(const Layout layout)
    : storage_(layout.storage),
      tags_(layout.tags),
      capacity_(layout.capacity),
      taps_(layout.taps),
      hidden_(layout.hidden),
      epoch_(0),
      first_(0),
      end_(0),
      layers_(0) {
    if (storage_ == nullptr || tags_ == nullptr)
        throw std::invalid_argument("passive capture: null storage or tags");
    if (capacity_ < 1 || capacity_ > (1 << 20))
        throw std::invalid_argument("passive capture: capacity must be 1..1048576 rows");
    if (taps_ < 1 || taps_ > kTapLayers)
        throw std::invalid_argument("passive capture: taps must be 1..8");
    if (hidden_ != kTapWidth)
        throw std::invalid_argument("passive capture: hidden must be the tap width");
}

bool PassiveCapture::arm(const CaptureArm arm) noexcept {
    if (arm.epoch == 0) return false;
    if (arm.first < 0 || arm.end <= arm.first) return false;
    const uint32_t mask = (1u << taps_) - 1u;
    const uint32_t layers = arm.layers & mask;
    if (layers == 0) return false;

    // The owner serializes this update against readers and other updates.
    epoch_.store(0, std::memory_order_release);
    first_.store(arm.first, std::memory_order_relaxed);
    end_.store(arm.end, std::memory_order_relaxed);
    layers_.store(layers, std::memory_order_relaxed);
    epoch_.store(arm.epoch, std::memory_order_release);
    return true;
}

void PassiveCapture::disarm() noexcept {
    epoch_.store(0, std::memory_order_release);
}

CaptureArm PassiveCapture::current() const noexcept {
    const uint64_t epoch = epoch_.load(std::memory_order_acquire);
    if (epoch == 0) return CaptureArm{0, 0, 0, 0};
    return CaptureArm{first_.load(std::memory_order_relaxed),
                      end_.load(std::memory_order_relaxed),
                      layers_.load(std::memory_order_relaxed), epoch};
}

TapWrite PassiveCapture::reserve(const int tap, const int64_t position,
                                 const uint64_t epoch) const noexcept {
    const TapWrite none{nullptr, nullptr};
    if (epoch == 0) return none;
    // The owner keeps the arm stable while reserve is running.
    if (epoch_.load(std::memory_order_acquire) != epoch) return none;
    if (tap < 0 || tap >= taps_) return none;
    if (position < 0 || position < first_.load(std::memory_order_relaxed) ||
        position >= end_.load(std::memory_order_relaxed))
        return none;
    if ((layers_.load(std::memory_order_relaxed) & (1u << tap)) == 0) return none;

    const std::size_t slot = slot_of(position);
    return TapWrite{
        storage_ + (slot * std::size_t(taps_) + std::size_t(tap)) * std::size_t(hidden_),
        tags_ + slot * std::size_t(taps_) + std::size_t(tap)};
}

}  // namespace herd::dflash2
