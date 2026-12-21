#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
solver=$here/../solver
py=${PYTHON:-python3}
"$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "Python 3.12+ is required (set PYTHON=...)" >&2; exit 1; }
if ! test -x "$here/engine/build/ev_tool" || ! test -x "$solver/build/app-ev/nlhe/fullcfr/build/fullcfr" ||
        ! test -x "$solver/build/app-lock/nlhe/cpp/build/nlhe_solve"; then
    echo "Building the solver (first run only, a few minutes)..."
    sh "$solver/build.sh"
    sh "$here/engine/build.sh"
    "$py" -B "$here/engine/r315.py"
fi
if ! test -x "$here/.venv/bin/python"; then
    "$py" -m venv "$here/.venv"
    "$here/.venv/bin/pip" -q install -r "$here/requirements.txt"
fi
cd "$here"
exec .venv/bin/python -m server.app --open "$@"
