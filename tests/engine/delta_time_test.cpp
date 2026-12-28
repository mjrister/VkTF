#include <chrono>
#include <thread>

#include <gtest/gtest.h>

import delta_time;

namespace {

using Clock = vktf::DeltaTime::Clock;
using FloatSeconds = vktf::DeltaTime::FloatSeconds;

constexpr std::chrono::milliseconds kSleepDuration{10};

TEST(DeltaTimeTest, IsZeroBeforeFirstUpdate) {
  const vktf::DeltaTime delta_time;
  EXPECT_EQ(delta_time.get(), FloatSeconds::zero());
}

TEST(DeltaTimeTest, MeasuresTimeBetweenUpdates) {
  vktf::DeltaTime delta_time;

  const auto previous_update_begin = Clock::now();
  delta_time.Update();
  const auto previous_update_end = Clock::now();

  std::this_thread::sleep_for(kSleepDuration);

  const auto current_update_begin = Clock::now();
  delta_time.Update();
  const auto current_update_end = Clock::now();

  const FloatSeconds min_elapsed_time = current_update_begin - previous_update_end;
  const FloatSeconds max_elapsed_time = current_update_end - previous_update_begin;

  EXPECT_GE(delta_time.get(), min_elapsed_time);
  EXPECT_LE(delta_time.get(), max_elapsed_time);
}

}  // namespace
