"""Make the downloadable app for the system this runs on, from solver programs that are already built
(solver/build.sh, app/engine/build.sh, app/engine/r315.py).

    python desktop/build.py

Result: desktop/dist/Riffle/ (the app folder) and an archive of it next to it.
"""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys

APP = Path(__file__).resolve().parents[1]
SOLVER = APP.parent / "solver"
HERE = APP / "desktop"
EXE = ".exe" if sys.platform == "win32" else ""
# Builds of the solver the app uses, under solver/build. Their compiled programs are shipped.
BUILDS = ["fast30", "ev63", "app-ev", "app-lock", "menu57", "r315"]
VERSION = "0.1.0"
NAMES = {"fullcfr", "nlhe_solve", "nlhe_sl", "nlhe_node", "nlhe_protect", "tree_stats"}


def named(f):
    """Modules a Python file imports by absolute name."""
    for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module


def stage(root):
    shutil.rmtree(root, ignore_errors=True)
    engine, app = root / "engine", root / "app"
    engine.mkdir(parents=True)
    for f in [*SOLVER.glob("*.py"), *SOLVER.glob("*.json")]:
        shutil.copy2(f, engine / f.name)
    shutil.copytree(SOLVER / "forest", engine / "forest")
    for build in BUILDS:
        found = 0
        for folder, _, files in os.walk(SOLVER / "build" / build, followlinks=True):
            for name in files:
                stem = name[: -len(EXE)] if EXE and name.endswith(EXE) else name
                if Path(folder).name == "build" and stem in NAMES:
                    dest = engine / "build" / Path(folder).relative_to(SOLVER / "build")
                    dest.mkdir(parents=True, exist_ok=True)
                    # On Windows the compiler adds .exe and some scripts look for the program without it,
                    # so ship it under both names.
                    for out in {stem, stem + EXE}:
                        shutil.copy2(Path(folder) / name, dest / out)
                    found += 1
        if not found:
            raise SystemExit(f"Nothing built in {SOLVER / 'build' / build}. Build the solver first (see the README).")
    shutil.copytree(APP / "web", app / "web")
    (app / "server").mkdir()
    shutil.copy2(APP / "server/search.py", app / "server/search.py")   # run as a script, like the solver's own
    (app / "engine/build").mkdir(parents=True)
    for tool in ("equity_tool", "ev_tool"):
        shutil.copy2(APP / "engine/build" / (tool + EXE), app / "engine/build" / (tool + EXE))
    shutil.copy2(APP.parent / "LICENSE", root / "LICENSE")


def main():
    work = HERE / "work"
    stage(work / "stage")
    # The solver scripts are shipped as files and run by the packaged Python, which must carry what they import.
    scripts = [*SOLVER.glob("*.py"), APP / "server/search.py"]
    local = {f.stem for f in scripts} | ({"resource"} if EXE else set())   # Windows has no resource module
    wanted = sorted({n for f in scripts for n in named(f) if n.split(".")[0] not in local
                     and (n.split(".")[0] in sys.stdlib_module_names or n.split(".")[0] == "numpy")})
    hidden = [x for n in wanted for x in ("--hidden-import", n)]
    sep = os.pathsep
    native = []
    if EXE:
        # Windows shows these under Properties > Details.
        names = dict(CompanyName="Riffle", FileDescription="Riffle", ProductName="Riffle",
                     InternalName="Riffle", OriginalFilename="Riffle.exe", FileVersion=VERSION, ProductVersion=VERSION)
        numbers = tuple(int(x) for x in VERSION.split(".")) + (0,)
        (work / "version.txt").write_text(
            f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), kids=[StringFileInfo([StringTable('040904B0', ["
            + ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in names.items())
            + "])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])\n")
        native = ["--version-file", str(work / "version.txt"), "--hidden-import", "webview"]
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--name", "Riffle",
                    "--distpath", str(HERE / "dist"), "--workpath", str(work / "pyinstaller"), "--specpath", str(work),
                    "--paths", str(APP), "--add-data", f"{work / 'stage'}{sep}.",
                    *(["--windowed"] if EXE else []), *hidden, *native, str(HERE / "main.py")], check=True)
    if EXE:
        # A download unpacked with Explorer is marked as coming from the internet, and .NET then refuses to load
        # the window's libraries unless the program says it trusts its own folder.
        (HERE / "dist/Riffle/Riffle.exe.config").write_text(
            '<configuration><runtime><loadFromRemoteSources enabled="true"/></runtime></configuration>')
    name = f"Riffle-{'windows' if EXE else sys.platform}-x64"
    print(shutil.make_archive(str(HERE / "dist" / name), "zip" if EXE else "gztar", HERE / "dist", "Riffle"))


if __name__ == "__main__":
    main()
