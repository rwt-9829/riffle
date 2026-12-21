// Shared plumbing of the nlhe command-line tools: config loading, peak RSS and
// the common main() conventions (build line, usage check, error reporting).
// teh_panel.cpp still has its own copies (it is edited on in-flight branches;
// switch it after they merge).
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include <cstdio>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "build_info.h"
#include "json.h"

namespace nlhe {

// Parses the JSON file at `path`; throws "cannot read config PATH" when it
// cannot be opened (and the parser's message when it is not valid JSON).
inline Json load_json_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read config " + path);
  std::stringstream buf;
  buf << in.rdbuf();
  return Json::parse(buf.str());
}

// Peak resident set size of this process, in bytes.
inline long long peak_rss_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS usage{};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &usage, sizeof(usage))) return 0;
  return static_cast<long long>(usage.PeakWorkingSetSize);
#else
  struct rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
  return ru.ru_maxrss;
#else
  return static_cast<long long>(ru.ru_maxrss) * 1024;
#endif
#endif
}

// Runs a tool's main body under the shared conventions:
// - stderr line 1 is the build line {"build": REV, "argv": [...]} (build_info.h);
// - fewer than `min_args` arguments (argv[0] excluded): "usage: USAGE" on
//   stderr, exit 2;
// - a configuration or input error (any std::exception escaping `body`: bad
//   JSON, missing key, malformed ranges, unreadable file, ...): one JSON line
//   {"error": message} on stdout (after any result lines already printed),
//   exit 2.
// Otherwise returns body()'s exit code.
template <class Body>
int run_tool(int argc, char** argv, int min_args, const char* usage, Body&& body) {
  print_build_info(argc, argv);
  if (argc < min_args + 1) {
    std::fprintf(stderr, "usage: %s\n", usage);
    return 2;
  }
  try {
#ifdef REBEL_LICENSE_GATE
#endif
    return body();
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::printf("{\"error\": %s}\n", json_escape(e.what()).c_str());
    std::fflush(stdout);
    return 2;
  }
}

}  // namespace nlhe
