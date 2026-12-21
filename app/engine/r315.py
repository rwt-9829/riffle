"""Build R315, the solver for wide single-raised flops, from solver/src/r315. Run after solver/build.sh."""
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess

SOLVER = Path(__file__).resolve().parents[2] / "solver"
OUT = SOLVER / "build/r315/nlhe/fullcfr/build"


def main():
    if platform.machine().lower() not in ("x86_64", "amd64"):
        print("R315 needs an x86-64 CPU with AVX2; wide single-raised flops will use the sampling solver instead.")
        return
    src = SOLVER / "build/r315"
    shutil.rmtree(src, ignore_errors=True)
    shutil.copytree(SOLVER / "src/r315", src)
    # The app shows the iteration count while this solver runs (progress.h). The solve itself is unchanged.
    cpp = src / "nlhe/fullcfr/fullcfr.cpp"
    text, tick = cpp.read_bytes(), b"      if (o.time_s > 0 && now_s() - t0 >= o.time_s) break;"
    if text.count(tick) != 1:
        raise SystemExit("R315's loop changed; update engine/r315.py")
    text = b'#include "progress.h"\n' + text.replace(tick, b"      app_progress(it);\n" + tick)
    if text.count(b"_aligned_free(") != 4:
        raise SystemExit("R315's allocation sites changed; update engine/r315.py")
    windows = os.name == "nt"
    # Outside Windows, memory from posix_memalign is released with free.
    cpp.write_bytes(text if windows else text.replace(b"_aligned_free(", b"std::free("))
    shutil.copy2(Path(__file__).with_name("progress.h"), cpp.parent)
    cxx = shlex.split(os.getenv("CXX", "g++"))
    flags = ["-O3", "-fno-trapping-math", "-std=c++17", "-fopenmp", "-Inlhe/cpp", "-march=haswell", "-fPIC"]
    OUT.mkdir(parents=True, exist_ok=True)
    units = ["nlhe/fullcfr/fullcfr.cpp", "nlhe/cpp/eqmatrix.cpp", "nlhe/cpp/handeval.cpp", "nlhe/cpp/tree.cpp"]
    extra = [f"-I{(SOLVER / 'win').as_posix()}", "-static", "-Wl,--stack,16777216", "-lpsapi"] if windows else []
    subprocess.run([*cxx, *flags, "-o", str(OUT / "fullcfr"), *units, *extra], cwd=src, check=True)


if __name__ == "__main__":
    main()
