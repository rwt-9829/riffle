"""Paths and limits. Override with environment variables."""
import os
from pathlib import Path

import sys

# Packaged app (desktop/build.py): code and solver sit inside the bundle, and what the user makes goes in their
# own app-data folder.
FROZEN = bool(getattr(sys, "frozen", False))


def user_data():
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Riffle"
    if sys.platform == "win32":
        return Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "Riffle"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "riffle"


if FROZEN:
    APP = (Path(sys._MEIPASS) / "app").resolve()
    ENGINE = (Path(sys._MEIPASS) / "engine").resolve()
    DATA = Path(os.getenv("SOLVER_DATA_DIR", user_data())).resolve()
else:
    APP = Path(__file__).resolve().parents[1]
    ENGINE = Path(os.getenv("SOLVER_ENGINE_DIR", APP.parent / "solver")).resolve()
    DATA = Path(os.getenv("SOLVER_DATA_DIR", APP / "data")).resolve()
EXE = ".exe" if sys.platform == "win32" else ""
EQUITY_TOOL = APP / ("engine/build/equity_tool" + EXE)
EV_TOOL = APP / ("engine/build/ev_tool" + EXE)
WEB = APP / "web"
THREADS = max(1, min(64, int(os.getenv("SOLVER_THREADS", os.cpu_count() or 4))))
MAX_SECONDS = 3600
MAX_ITERATIONS = 1_000_000
ITERATION_TIMEOUT = 6 * 3600
MIN_SECONDS = 0.5
DEFAULT_SECONDS = 9.2
KEEP_SOLVES = int(os.getenv("SOLVER_KEEP", "300"))
# Fewest iterations seen to give a settled strategy: below this, frequencies can still move a lot.
FEW = dict(flop=200, turn=150, river=100)
