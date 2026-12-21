// Build provenance of the nlhe tools: the revision stamped at build time
// (build/build_rev.cpp, written by build_rev.sh at every make; never a
// compiler define, which stale objects would keep), the numerics-changing
// build options (nlhe_build_options, eqmatrix.cpp: "+scalar_allin" with
// -DNLHE_SCALAR_ALLIN, else empty) and the command line.
#pragma once
#include <cstdio>
#include <string>

#include "json.h"

extern "C" const char nlhe_build_rev[];
extern "C" const char nlhe_build_options[];

namespace nlhe {

// First stderr line of every tool: {"build": REV + options, "argv": [...]}.
inline void print_build_info(int argc, char** argv) {
  std::string s = "{\"build\": " + json_escape(std::string(nlhe_build_rev) + nlhe_build_options) + ", \"argv\": [";
  for (int i = 0; i < argc; ++i) s += (i ? ", " : "") + json_escape(argv[i]);
  std::fprintf(stderr, "%s]}\n", s.c_str());
  std::fflush(stderr);
}

}  // namespace nlhe
