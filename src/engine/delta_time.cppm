module;

#include <chrono>

export module delta_time;

namespace vktf {

/** @brief A utility for measuring the time between each frame. */
export class [[nodiscard]] DeltaTime {
public:
  /** @brief A type alias for @c std::chrono::steady_clock that represents the clock for measuring time. */
  using Clock = std::chrono::steady_clock;

  /** @brief A type alias for @c std::chrono::duration that represents time as float seconds. */
  using FloatSeconds = std::chrono::duration<float>;

  /** @brief Gets the amount of time elapsed since the previous frame in seconds. */
  [[nodiscard]] FloatSeconds get() const noexcept { return delta_time_; }

  /** @brief Calculates the amount of time elapsed since this function was last called. */
  void Update() noexcept;

private:
  Clock::time_point previous_time_ = Clock::now();
  FloatSeconds delta_time_{0.0f};
};

}  // namespace vktf

module :private;

namespace vktf {

void DeltaTime::Update() noexcept {
  const auto current_time = Clock::now();
  delta_time_ = std::chrono::duration_cast<FloatSeconds>(current_time - previous_time_);
  previous_time_ = current_time;
}

}  // namespace vktf
