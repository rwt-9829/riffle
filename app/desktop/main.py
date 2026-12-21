"""The packaged app: starts the local service and shows the page, in a window of its own on Windows and in the
default browser elsewhere.

    Riffle                 open the app
    Riffle --serve PORT    only the service, on that port (used by desktop/smoke.py)

The packaged app has no separate Python. To run one of the solver's scripts it starts itself again with --script.
"""
import os
from pathlib import Path
import subprocess
import sys
import threading


def quiet():
    """A windowed Windows program has no console: give output somewhere to go and keep the solver programs
    it starts from each opening a console window of their own."""
    if sys.platform != "win32":
        return
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    start = subprocess.Popen.__init__

    def hidden(self, *args, **kwargs):
        kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
        start(self, *args, **kwargs)
    subprocess.Popen.__init__ = hidden


def script():
    import runpy
    target = Path(sys.argv[2])
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(target.parent))
    if sys.platform == "win32":
        # The solver scripts read CPU time through the Unix-only resource module; windows_usage.py stands in for it.
        import importlib
        sys.path.append(str(Path(sys._MEIPASS) / "engine"))
        sys.modules["resource"] = importlib.import_module("windows_usage")
    runpy.run_path(str(target), run_name="__main__")


def service(port):
    from http.server import ThreadingHTTPServer
    from server import app, config
    config.DATA.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), app.Handler)


def webview2():
    """Whether Windows' web view is installed; without it the window would use the Internet Explorer engine."""
    import winreg
    client = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for root, key in ((winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + client), (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + client),
                      (winreg.HKEY_CURRENT_USER, "SOFTWARE\\" + client)):
        try:
            with winreg.OpenKey(root, key) as k:
                if winreg.QueryValueEx(k, "pv")[0] not in ("", "0.0.0.0"):
                    return True
        except OSError:
            pass
    return False


def window(url):
    """The page in a window of its own. False when this computer cannot show one."""
    try:
        if not webview2():
            return False
        import webview
        from server import config
        try:
            screen = webview.screens[0]
            wide, tall = screen.width, screen.height
        except Exception:
            wide, tall = 1540, 1040
        width, height = min(1500, wide - 40), min(950, tall - 90)
        webview.settings["ALLOW_DOWNLOADS"] = True   # CSV and JSON export
        webview.create_window("Riffle", url, width=width, height=height, x=(wide - width) // 2, y=(tall - 50 - height) // 2,
                              min_size=(min(900, width), min(600, height)))
        webview.start(gui="edgechromium", storage_path=str(config.DATA / "window"), private_mode=False)
        return True
    except Exception:
        return False


def main():
    if "--serve" in sys.argv:
        return service(int(sys.argv[sys.argv.index("--serve") + 1])).serve_forever()
    server = service(0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if sys.platform == "win32" and window(url):
        return
    import webbrowser
    webbrowser.open(url)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"Riffle is open in your browser at {url}.\n\nPress OK to close Riffle.", "Riffle", 0x40)
    else:
        print(f"Riffle on {url}. Ctrl-C to stop.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    quiet()
    if len(sys.argv) > 2 and sys.argv[1] == "--script":
        script()
    else:
        main()
