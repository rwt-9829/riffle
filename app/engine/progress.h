// The app shows the iteration count while a solve runs. The solver writes it to the file the app names,
// at most ten times a second; nothing about the solve itself changes.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>

inline void app_progress(int done) {
  static const char* path = std::getenv("SOLVER_PROGRESS");
  if (!path || !*path || done <= 0) return;
  using clock = std::chrono::steady_clock;
  static clock::time_point last;
  const clock::time_point now = clock::now();
  if (last != clock::time_point() && now - last < std::chrono::milliseconds(100)) return;
  last = now;
  if (FILE* f = std::fopen(path, "wb")) {
    std::fprintf(f, "%d\n", done);
    std::fclose(f);
  }
}
