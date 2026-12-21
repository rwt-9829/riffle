// Product stopping policy. No card identities or board textures are inputs.
#pragma once
#include <algorithm>

namespace nlhe {

struct NodeSchedule {
  int first, step;
};

inline NodeSchedule node_schedule(bool turn, double spr, int live_hands, int decisions) {
  // A large, deep turn starts just after the 64-update average reset. Small,
  // shallow and river subgames get an early check after the 16-update reset.
  return {turn && spr >= 3.0 && live_hands >= 256 && decisions >= 128 ? 65 : 17, turn ? 3 : 2};
}

class DecisionBudget {
 public:
  explicit DecisionBudget(double seconds) : seconds_(seconds) {}
  void observe_iteration(double seconds) {
    // Decay slowly, so a brief fast iteration cannot erase a thermal slowdown.
    iteration_s_ = std::max(seconds, 0.98 * iteration_s_);
  }
  void observe_check(double seconds) { check_s_ = std::max(check_s_, seconds); }
  double reserve_s() const { return 0.05 + std::max(0.03, 1.5 * check_s_); }
  bool stop(double elapsed) const {
    return seconds_ > 0 && elapsed + 1.5 * iteration_s_ + reserve_s() >= seconds_;
  }
  double iteration_s() const { return iteration_s_; }

 private:
  double seconds_, iteration_s_ = 0, check_s_ = 0;
};

}  // namespace nlhe
