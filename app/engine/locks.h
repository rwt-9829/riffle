// Node locks for the app. APP_LOCKS names a file of strategies that stay fixed while the rest is solved:
// int32 count, then per lock: int32 length, the actions leading to the decision ("x b300"), int32 actions,
// int32 width, and [action][width] float32 probabilities in the engine's hand layout.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

struct AppLock {
  std::string path;
  int actions = 0;
  std::vector<float> rows;
};

inline std::vector<AppLock> app_locks(int width) {
  std::vector<AppLock> out;
  const char* name = std::getenv("APP_LOCKS");
  if (!name || !*name) return out;
  FILE* f = std::fopen(name, "rb");
  int32_t count = 0;
  if (!f || std::fread(&count, 4, 1, f) != 1 || count < 0 || count > 100000) throw std::runtime_error("cannot read the locks");
  for (int i = 0; i < count; ++i) {
    int32_t head[1], tail[2];
    AppLock k;
    if (std::fread(head, 4, 1, f) != 1 || head[0] < 0 || head[0] > 4096) throw std::runtime_error("bad lock file");
    k.path.resize(head[0]);
    if ((head[0] && std::fread(&k.path[0], 1, head[0], f) != size_t(head[0])) || std::fread(tail, 4, 2, f) != 2 ||
        tail[0] < 1 || tail[0] > 64 || tail[1] != width)
      throw std::runtime_error("bad lock file");
    k.actions = tail[0];
    k.rows.resize(size_t(tail[0]) * width);
    if (std::fread(k.rows.data(), 4, k.rows.size(), f) != k.rows.size()) throw std::runtime_error("short lock file");
    out.push_back(std::move(k));
  }
  std::fclose(f);
  return out;
}

// The actions from the root to a node of the root's street.
template <class Nodes>
std::string app_path(const Nodes& nd, int i) {
  std::string s;
  for (; nd[i].parent >= 0; i = nd[i].parent) s = s.empty() ? nd[i].token : nd[i].token + " " + s;
  return s;
}

// For every node, its locked strategy or null. Every lock must name a decision with that many actions.
template <class Nodes, class Usable>
std::vector<const float*> app_lock_table(const Nodes& nd, const std::vector<AppLock>& locks, Usable usable) {
  std::vector<const float*> at(nd.size(), nullptr);
  for (const AppLock& k : locks) {
    bool found = false;
    for (size_t i = 0; i < nd.size() && !found; ++i)
      if (usable(int(i)) && nd[i].num_children == k.actions && app_path(nd, int(i)) == k.path) {
        at[i] = k.rows.data();
        found = true;
      }
    if (!found) throw std::runtime_error("lock \"" + k.path + "\" is not a decision of this street");
  }
  return at;
}
