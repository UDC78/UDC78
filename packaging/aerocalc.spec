# PyInstaller: две программы в одной папке — AeroCalc.exe (окно) и aerocalc-cli.exe (командная строка).
# Сборка: pyinstaller packaging/aerocalc.spec --noconfirm
import os
ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
datas = [(os.path.join(ROOT, "examples"), "examples")]
datas += [(os.path.join(ROOT, "aerocalc", "data", "airfoils.json.gz"), os.path.join("aerocalc", "data")),
          (os.path.join(ROOT, "aerocalc", "data", "neuralfoil"), os.path.join("aerocalc", "data", "neuralfoil"))]
hidden = ["aerocalc.pyro", "aerocalc.gui", "matplotlib.backends.backend_agg"]
excludes = ["PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "pytest", "scipy", "pandas"]


def analysis(script):
    return Analysis([os.path.join(ROOT, "packaging", script)], pathex=[ROOT], datas=datas,
                    hiddenimports=hidden, excludes=excludes, noarchive=False)


a_gui = analysis("gui_entry.py")
a_cli = analysis("cli_entry.py")
MERGE((a_gui, "gui_entry", "AeroCalc"), (a_cli, "cli_entry", "aerocalc-cli"))

icon = os.path.join(ROOT, "packaging", "aerocalc.ico")
icon = icon if os.path.exists(icon) else None

exe_gui = EXE(PYZ(a_gui.pure), a_gui.scripts, [], exclude_binaries=True, name="AeroCalc",
              console=False, icon=icon)
exe_cli = EXE(PYZ(a_cli.pure), a_cli.scripts, [], exclude_binaries=True, name="aerocalc-cli",
              console=True, icon=icon)
coll = COLLECT(exe_gui, a_gui.binaries, a_gui.datas, exe_cli, a_cli.binaries, a_cli.datas,
               name="AeroCalc")
