#pragma once

#include "device.hpp"

#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>

namespace snap::lane_b {

struct Timing {
  using Clock = std::chrono::steady_clock;

  struct Sample { double seconds = 0.; int count = 0; };
  size_t coefficient_bytes = 0, basis_capacity_bytes = 0;
  int64_t setup_peak_allocated_bytes = 0;
  bool active = false;
  bool split_exchange = false;
  std::map<std::string, Sample> samples;
  std::mutex mutex;

  void add(const std::string& name, double seconds) {
    std::lock_guard<std::mutex> lock(mutex);
    samples[name].seconds += seconds;
    ++samples[name].count;
  }

  template <typename F>
  decltype(auto) measure(const std::string& name, const torch::Device& device, F body) {
    if (!active) return body();
    device_wait(device);
    auto start = Clock::now();
    if constexpr (std::is_void_v<decltype(body())>) {
      body();
      device_wait(device);
      add(name, elapsed(start));
    } else {
      auto result = body();
      device_wait(device);
      add(name, elapsed(start));
      return result;
    }
  }

  static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }
};
}  // namespace snap::lane_b
