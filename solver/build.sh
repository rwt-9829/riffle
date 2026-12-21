#!/bin/sh
# Builds the solver programs from solver/src into solver/build. Needs g++ with OpenMP (GCC 11 or later).
set -eu
cd "$(dirname "$0")"
jobs=${JOBS:-$( (nproc || sysctl -n hw.ncpu) 2>/dev/null || echo 4)}
case "$(uname -m):$(uname -s)" in
    arm64:Darwin) arch=-mcpu=apple-m1; arm=1 ;;
    aarch64:*|arm64:*) arch=-mcpu=native; arm=1 ;;
    *) arch=-march=native; arm= ;;
esac
# SOLVER_ARCH overrides the CPU the programs are built for (downloads use -march=x86-64-v3: any AVX2 computer).
arch=${SOLVER_ARCH:-$arch}
cc=${CXX:-g++}
if test -z "${CXX:-}" && command -v g++-16 >/dev/null; then cc=g++-16; fi
flags="-O3 $arch -fno-trapping-math -std=c++17 -fopenmp -fPIC"
# Windows (MSYS2 UCRT64): win/sys stands in for the POSIX headers, the programs need no DLLs, and the stack is 16 MB.
win=
libs=
case "$(uname -s)" in MINGW*|MSYS*) win=1; flags="$flags -I$(pwd)/win"; libs="-static -Wl,--stack,16777216 -lpsapi" ;; esac

rm -rf build
mkdir build
cp -R src/. build/
root=$(pwd)/build
if test -n "$win"; then
    # Aligned memory comes from _aligned_malloc there (win/sys/mman.h) and has its own release call.
    for f in build/*/nlhe/fullcfr/*.cpp; do
        sed 's/std::free(/_aligned_free(/g' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
    done
fi
if test -n "$arm"; then
    # The sources use x86 vector intrinsics; on ARM they are translated by SIMDe (MIT licence).
    tar -xzf vendor/simde-71fd833d9666.tar.gz -C build
    mv build/simde-71fd833d9666141edcd1d3c109a80e228303d8d7/simde build/simde
    rm -rf build/simde-71fd833d9666141edcd1d3c109a80e228303d8d7
fi

# Turn and river solver, and the shared hand evaluation and tree code.
cd "$root/nlhe/cpp"
mkdir build
common="handeval tree solver dl net equity eqmatrix product fullgame bucket_river_leaf build_rev"
node="lrebel flop_dl v1_generator turn_expand flop_expand nlhe_node"
ls *.cpp | grep -v '^protect27\.cpp$' | sed 's/\.cpp$//' |
    xargs -P "$jobs" -I{} "$cc" $flags -I"$root" -c {}.cpp -o build/{}.o
objs() { for o in "$@"; do printf 'build/%s.o ' "$o"; done; }
"$cc" $flags $(objs $common sl v1_generator sl_main) -o build/nlhe_sl $libs
"$cc" $flags $(objs $common sl v1_generator main) -o build/nlhe_solve $libs
"$cc" $flags $(objs $common tree_stats) -o build/tree_stats $libs
"$cc" $flags $(objs $common $node) -o build/nlhe_node $libs
"$cc" $flags -I"$root" -I. -o build/nlhe_protect protect27.cpp $(objs $common sl v1_generator) $libs

# Flop solver on exact tables.
cd "$root/fast30/nlhe"
ln -s ../../nlhe/cpp cpp
mkdir fullcfr/build
(cd fullcfr && "$cc" $flags -I"$root" -I../cpp -o build/fullcfr runouts.cpp ../cpp/build/eqmatrix.o ../cpp/build/handeval.o ../cpp/build/tree.o $libs)

# Flop solver that samples later streets, without and with the EV pass.
cd "$root/menu57/nlhe"
mkdir cpp/build fullcfr/build "$root/ev63/nlhe/fullcfr/build"
cp "$root/nlhe/cpp/build/eqmatrix.o" "$root/nlhe/cpp/build/handeval.o" cpp/build/
for v in menu57 ev63; do
    (cd "$root/$v/nlhe/fullcfr" && "$cc" $flags -I"$root" -I"$root/menu57/nlhe/cpp" -o build/fullcfr guarded.cpp \
        "$root/menu57/nlhe/cpp/build/eqmatrix.o" "$root/menu57/nlhe/cpp/build/handeval.o" "$root/menu57/nlhe/cpp/tree.cpp" $libs) &
done
wait
test -x "$root/menu57/nlhe/fullcfr/build/fullcfr" && test -x "$root/ev63/nlhe/fullcfr/build/fullcfr"
