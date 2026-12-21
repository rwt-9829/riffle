#!/bin/sh
# Builds the app's helpers next to the solver. Run after solver/build.sh,
# with the same compiler (the objects they link were built with OpenMP).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
native=$here/../../solver/build/nlhe/cpp
case "$(uname -m):$(uname -s)" in
    arm64:Darwin) arch=-mcpu=apple-m1 ;;
    aarch64:*|arm64:*) arch=-mcpu=native ;;
    *) arch=-march=native ;;
esac
arch=${SOLVER_ARCH:-$arch}
cc=${CXX:-g++}
if test -z "${CXX:-}" && command -v g++-16 >/dev/null; then cc=g++-16; fi
libs=
case "$(uname -s)" in MINGW*|MSYS*) arch="$arch -I$here/../../solver/win"; libs="-static -Wl,--stack,16777216 -lpsapi" ;; esac
mkdir -p "$here/build"
for tool in equity_tool ev_tool; do
    "$cc" -O3 $arch -std=c++17 -fopenmp -I"$native" "$here/$tool.cpp" \
        "$native/build/equity.o" "$native/build/handeval.o" -o "$here/build/$tool" $libs
done

# The research EV pass reports action values at the root only. This copy also writes them for
# every other flop decision, so the app can show EV anywhere in the flop tree. The solver is unchanged.
bench=$here/../../solver
src=$bench/build/ev63/nlhe/fullcfr
cpp=$bench/build/menu57/nlhe/cpp
if test -f "$src/fullcfr.cpp"; then
    dest=$bench/build/app-ev/nlhe/fullcfr
    mkdir -p "$dest/build"
    cp "$src"/*.h "$dest/"
    mark='if (node==0 && locked && frzT) root_actions63.assign(cv,cv+size_t(A)*NS);'
    grep -qF "$mark" "$src/fullcfr.cpp" || { echo "The EV pass changed; update $0" >&2; exit 1; }
    line='const bool locked = o.lock == nd.player || o.lock == 3;'
    tick='if (o.time_s > 0 && now_s() - t0 >= o.time_s) break;'
    for needed in "$line" 'if (warm) sg = opening[node].data();' 'if (local_br63) {' "$tick"; do
        grep -qF "$needed" "$src/fullcfr.cpp" || { echo "The flop solver changed; update $0" >&2; exit 1; }
    done
    cp "$here/locks.h" "$here/progress.h" "$dest/"
    # Node locks (locks.h): a locked decision plays its fixed strategy, is never trained and is not improved on.
    awk -v mark="$mark" -v line="$line" -v tick="$tick" '
    NR == 1 { print "#include \"locks.h\""; print "#include \"progress.h\"" }
    index($0, tick) { print "      app_progress(it);" }
    index($0, line) {
        print "    static const std::vector<AppLock> app_all = app_locks(NS);"
        print "    static const std::vector<const float*> app_at = app_lock_table(G.nd, app_all, [&](int i) { return SF[i] != nullptr; });"
        print "    const float* app = app_at[node];"
        print "    if (app) std::memcpy(SF[node], app, sizeof(float) * size_t(A) * NS);"
        print "    const bool locked = o.lock == nd.player || o.lock == 3 || app;"
        next
    }
    index($0, "if (warm) sg = opening[node].data();") { sub(/if \(warm\)/, "if (warm \\&\\& !app)") }
    index($0, "if (local_br63) {") {
        print "      if (local_br63 && app) {"
        print "        std::fill_n(out, NS, 0.0f);"
        print "        for (int a=0; a<A; ++a)"
        print "          for (int h=0; h<NS; ++h) out[h] += sg[size_t(a)*NS+h] * cv[size_t(a)*NS+h];"
        print "        return;"
        print "      }"
    }
    { print }
    index($0, mark) {
        print "      if (locked && frzT) {"
        print "        static FILE* app_nodes = std::fopen(\"ev-nodes.bin\", \"wb\");"
        print "        const int32_t head[2] = {nd.player, A};"
        print "        if (!app_nodes || std::fwrite(head, sizeof(head), 1, app_nodes) != 1 ||"
        print "            std::fwrite(cv, sizeof(float), size_t(A)*NS, app_nodes) != size_t(A)*NS || std::fflush(app_nodes))"
        print "          throw std::runtime_error(\"could not write ev-nodes.bin\");"
        print "      }"
    }' "$src/fullcfr.cpp" > "$dest/fullcfr.cpp"
    "$cc" -O3 $arch -I"$bench/build" -fno-trapping-math -std=c++17 -fopenmp -fPIC -I"$cpp" \
        -o "$dest/build/fullcfr" "$dest/fullcfr.cpp" "$cpp/build/eqmatrix.o" "$cpp/build/handeval.o" "$cpp/tree.cpp" $libs
fi

# Turn and river solves: the solver can hold any decision of its street fixed, but its command line cannot ask for it.
# This copy of the entry point reads the app's locks; everything else is the research build.
core=$bench/build/fast30/nlhe/cpp
if test -f "$core/main.cpp"; then
    dest=$bench/build/app-lock/nlhe
    mkdir -p "$dest/cpp/build"
    # The flop solver of this build, with the iteration count reported while it runs (progress.h).
    flop=$bench/build/fast30/nlhe/fullcfr
    tick='if (o.time_s > 0 && now_s() - t0 >= o.time_s) break;'
    grep -qF "$tick" "$flop/runouts.cpp" || { echo "The flop solver's loop changed; update $0" >&2; exit 1; }
    if test -L "$dest/fullcfr"; then rm "$dest/fullcfr"; fi
    mkdir -p "$dest/fullcfr/build"
    cp "$flop"/*.h "$here/progress.h" "$dest/fullcfr/"
    awk -v tick="$tick" '
    NR == 1 { print "#include \"progress.h\"" }
    index($0, tick) { print "      app_progress(it);" }
    { print }' "$flop/runouts.cpp" > "$dest/fullcfr/runouts.cpp"
    "$cc" -O3 $arch -I"$bench/build" -fno-trapping-math -std=c++17 -fopenmp -fPIC -I"$core" \
        -o "$dest/fullcfr/build/fullcfr" "$dest/fullcfr/runouts.cpp" "$core/build/eqmatrix.o" "$core/build/handeval.o" "$core/build/tree.o" $libs
    for f in "$core"/build/*; do
        case "$f" in */nlhe_solve|*/main.o) ;; *) ln -sf "$f" "$dest/cpp/build/" ;; esac
    done
    line='Solver solver(tree, ranges, prm);'
    grep -qF "$line" "$core/main.cpp" || { echo "The solver entry point changed; update $0" >&2; exit 1; }
    step='    done += step;'
    grep -qF "$step" "$core/main.cpp" || { echo "The solver's loop changed; update $0" >&2; exit 1; }
    awk -v line="$line" -v step="$step" '
    NR == 1 { print "#include \"locks.h\""; print "#include \"progress.h\"" }
    { print }
    $0 == step { print "    app_progress(done);" }
    index($0, line) {
        print "  const std::vector<AppLock> app_all = app_locks(1326);"
        print "  const std::vector<const float*> app_at = app_lock_table(tree.nodes(), app_all, [&](int i) {"
        print "    return tree.node(i).type == NodeType::kDecision && tree.node(i).chance_depth == 0; });"
        print "  for (size_t i = 0; i < app_at.size(); ++i) if (app_at[i]) solver.set_lock(int(i), app_at[i]);"
    }' "$core/main.cpp" > "$dest/cpp/app_main.cpp"
    objs=""
    for o in handeval tree solver dl net equity eqmatrix product fullgame bucket_river_leaf build_rev sl v1_generator; do
        objs="$objs $core/build/$o.o"
    done
    "$cc" -O3 $arch -fno-trapping-math -std=c++17 -fopenmp -fPIC -I"$core" -I"$here" \
        "$dest/cpp/app_main.cpp" $objs -o "$dest/cpp/build/nlhe_solve" $libs
fi
