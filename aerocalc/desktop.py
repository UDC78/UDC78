"""Окно программы AeroCalc: интерфейс в WebView2 (Edge) на Windows, иначе в браузере по умолчанию.

Запуск: `aerocalc-app` или AeroCalc.exe. Ключи: --browser (открыть в браузере), --workdir ПАПКА, --port N.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser

from . import __version__
from .app_server import App, start_server


def _browser_mode(url: str, srv):
    """Без WebView2: интерфейс в браузере, маленькое окно держит программу запущенной."""
    webbrowser.open(url)
    try:
        import tkinter as tk
    except ImportError:
        print(f"AeroCalc {__version__}: интерфейс открыт в браузере: {url}\nДля выхода нажмите Ctrl+C.")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
        return
    root = tk.Tk()
    root.title("AeroCalc")
    root.geometry("380x130")
    tk.Label(root, text=f"AeroCalc {__version__} работает.\nИнтерфейс открыт в браузере.", pady=10).pack()
    bar = tk.Frame(root)
    bar.pack()
    tk.Button(bar, text="Открыть снова", command=lambda: webbrowser.open(url)).pack(side="left", padx=6)
    tk.Button(bar, text="Выход", command=root.destroy).pack(side="left", padx=6)
    root.mainloop()


def selftest(url: str) -> int:
    import json
    import urllib.request
    try:
        html = urllib.request.urlopen(url, timeout=20).read().decode()
        info = json.loads(urllib.request.urlopen(url + "app/info", timeout=20).read())
        schema = json.loads(urllib.request.urlopen(url + "app/schema", timeout=20).read())
        rows = json.loads(urllib.request.urlopen(url + "app/airfoils?q=clark&limit=2", timeout=60).read())
        ok = "AeroCalc" in html and info["examples"] and len(schema["sections"]) > 10 and rows
    except Exception as e:                                     # noqa: BLE001
        print("selftest:", e, file=sys.stderr)
        return 1
    print(f"selftest OK: {len(info['examples'])} examples, {len(schema['sections'])} form sections")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aerocalc-app", description="Окно программы AeroCalc")
    ap.add_argument("--browser", action="store_true", help="открыть интерфейс в браузере вместо окна")
    ap.add_argument("--workdir", help="рабочая папка (по умолчанию Документы\\AeroCalc)")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--open", dest="open_file", help="сразу открыть файл самолёта или пиростарта")
    ap.add_argument("file", nargs="?", help="файл для открытия (перетаскивание на значок программы)")
    ap.add_argument("--selftest", action="store_true", help="проверить сервер и файлы интерфейса и выйти (код 0 — норма)")
    a = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):                    # консоль Windows (cp1252/cp866) и кириллица
        if st is not None and hasattr(st, "reconfigure"):
            st.reconfigure(errors="backslashreplace")

    app = App(a.workdir)
    srv, url = start_server(app, a.port)
    if a.selftest:
        return selftest(url)
    target = a.open_file or a.file
    if target:
        from pathlib import Path
        from urllib.parse import quote
        url += "?open=" + quote(str(Path(target).resolve()))
    if a.browser:
        return _browser_mode(url, srv)
    try:
        import webview
    except ImportError:
        return _browser_mode(url, srv)

    win = webview.create_window(f"AeroCalc {__version__}", url, width=1440, height=900, min_size=(1000, 640),
                                text_select=True, confirm_close=False)
    app.window = win
    try:
        webview.start(gui="edgechromium" if sys.platform.startswith("win") else None, debug=False,
                      private_mode=False, storage_path=str(app.work / ".webview"))
    except Exception as e:                                     # noqa: BLE001 — нет WebView2 / GTK / Qt
        print(f"Встроенное окно недоступно ({e}); открываю интерфейс в браузере.", file=sys.stderr)
        app.window = None
        _browser_mode(url, srv)
    finally:
        threading.Thread(target=srv.shutdown, daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
