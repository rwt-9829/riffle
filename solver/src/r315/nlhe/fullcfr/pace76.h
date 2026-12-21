// Time-limited training on the complete current street. Choose a turn
// sample size before a block of alternating updates. Save every choice
// so fixed-work replays need no clock decisions.
struct TurnBudget {
  static constexpr int block = 8;
  std::vector<int> sizes;
  int visits[49]{}, total = 0, before = 0;
  double last_s = 0, per_card = 0, fraction = 0;

  explicit TurnBudget(const Opts& o) {
    if (!o.pace_s && o.turn_blocks.empty()) return;
    if ((o.pace_s && (!std::isfinite(o.pace_s) || o.pace_s <= 0 || !o.turn_blocks.empty())) ||
        !o.batch || !o.exact_ai || o.groups != 1 || o.direct || o.eval_every >= 0 ||
        o.lock >= 0 || o.avg_river || o.siso || o.kt < 1 || o.kt > 49 || o.iters <= 0 ||
        o.ttie || o.rtie || o.tmem || o.tclass || o.turncls || o.inner || o.exactpay ||
        o.trainsub || o.turn_baseline == 2 || o.flopx != 1 || !o.cut_in.empty() ||
        !o.cut_out.empty() || !o.load_state.empty() || !o.save_state.empty() ||
        !o.save_regrets.empty() || !o.load_regrets.empty())
      throw std::runtime_error("turn budget requires ordinary sampled flop training");
    if (!o.turn_blocks.empty()) {
      if (o.turn_blocks.size() != 1 + (o.iters - 1) / block)
        throw std::runtime_error("turn_blocks needs exactly one size per block");
      for (int k : o.turn_blocks)
        if (k < 1 || k > 49) throw std::runtime_error("expected 1 to 49 turn cards");
    }
  }

  void begin(Solver& s, double elapsed) {
    if (s.done % block) return;
    auto& o = s.o;
    if (!o.turn_blocks.empty()) {
      o.kt = o.turn_blocks[s.done / block];
    } else if (total > before) {
      // The cost includes the fixed flop passes, dispatch, and training.
      // Re-estimate as batch size and CPU speed change.
      const double observed = (elapsed - last_s) / (total - before);
      per_card = per_card > 0 ? .6 * per_card + .4 * observed : observed;
      const double left = (o.pace_s - elapsed) / (o.iters - s.done);
      const double target = std::clamp(left / std::max(per_card, 1.e-9), 1., 49.);
      const double q = std::min(target, 2. * o.kt) + fraction;
      o.kt = int(q);
      fraction = q - o.kt;
    }
    before = total;
    last_s = elapsed;
    sizes.push_back(o.kt);
  }

  void record(const Solver& s) {
    if (s.sT.size() != size_t(s.o.kt)) throw std::runtime_error("short turn draw");
    for (int i : s.sT) { ++visits[i]; ++total; }
  }

  void report() const {
    if (sizes.empty()) return;
    std::printf("{\"turn_budget\":{\"block\":%d,\"sampled_turns\":%d,\"sizes\":[", block, total);
    for (size_t i = 0; i < sizes.size(); ++i) std::printf("%s%d", i ? "," : "", sizes[i]);
    std::printf("],\"visits\":[");
    for (int i = 0; i < 49; ++i) std::printf("%s%d", i ? "," : "", visits[i]);
    std::printf("]}}\n");
  }
};

