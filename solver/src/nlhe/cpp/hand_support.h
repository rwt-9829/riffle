// Research-only per-player support query gate. False is a no-op everywhere.
#pragma once
#include "json.h"
#include <stdexcept>
#include <string>

namespace nlhe {
inline bool hand_support_key(const Json& cfg) {
  if (!cfg.has("hand_support")) return false;
  if (cfg.at("hand_support").type != Json::kBool)
    throw std::runtime_error("hand_support must be true or false");
  if (!cfg.get_bool("hand_support", false)) return false;
  const std::string mode = cfg.get_str("mode", "auto");
  if ((mode != "dl" && mode != "auto") || !cfg.has("root") ||
      cfg.at("root").get_str("street", "") != "flop" || !cfg.has("flop_expand"))
    throw std::runtime_error("hand_support: dl flop query with flop_expand only");
  if (cfg.get_str("flop_leaf", "flop_net") != "flop_net" || !cfg.has("net_flop") ||
      cfg.at("flop_expand").get_str("turn_end", "river_avg") != "net")
    throw std::runtime_error("hand_support: net_flop and flop_expand.turn_end net only");
  if (cfg.get_bool("compact", false) || cfg.get_str("dl_algo", "dcfr") != "dcfr")
    throw std::runtime_error("hand_support: float DCFR only");
  for (const char* key : {"lrebel", "turn_expand", "shadow_averages", "flop_expand_record", "flop_expand_shadow",
                          "flop_inject", "flop_oracle_record", "flop_oracle_replay", "export_assembled",
                          "river_log", "continuation", "exploitability"})
    if (cfg.has(key)) throw std::runtime_error(std::string("hand_support: not with ") + key);
  return true;
}
}  // namespace nlhe
