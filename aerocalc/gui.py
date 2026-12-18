"""Окно программы AeroCalc (tkinter) — запуск расчётов без командной строки, в том числе из AeroCalc.exe.

Все расчёты выполняются теми же командами, что и в консоли (aerocalc.cli.main), в фоновом потоке;
вывод показывается в журнале, готовые отчёты открываются в браузере.
"""
from __future__ import annotations

import io
import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
import webbrowser
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .paths import examples_dir, user_dir

RE_LIST = ["50000", "100000", "200000", "500000", "1000000"]
SORTS = {"Cl/Cd max": "ld", "Cl max": "clmax", "Cd min": "cdmin", "Имя": "name", "Толщина": "thickness"}
GOALS = {"скороподъёмность (Vy)": "climb", "взлётная дистанция": "takeoff", "расход в крейсере": "cruise",
         "тяга на месте": "static"}


def open_path(p) -> None:
    """Открыть файл или папку программой по умолчанию (HTML — в браузере)."""
    p = Path(p)
    if not p.exists():
        return
    if p.suffix.lower() in (".html", ".htm"):
        webbrowser.open(p.resolve().as_uri())
    elif sys.platform.startswith("win"):
        os.startfile(str(p))                                    # noqa: S606 — путь, выбранный пользователем
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


class _QueueWriter(io.TextIOBase):
    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(("log", s))
        return len(s)

    def flush(self):
        pass


def prepare_examples(dest: Path | None = None) -> Path:
    """Скопировать примеры в рабочую папку пользователя (не перезаписывая изменённые им файлы)."""
    dest = Path(dest or user_dir()) / "examples"
    src = examples_dir()
    for f in src.rglob("*"):
        if f.is_file():
            t = dest / f.relative_to(src)
            if not t.exists():
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t)
    return dest


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        root.title(f"AeroCalc {__version__} — расчёт характеристик самолёта")
        root.geometry("1120x820")
        root.minsize(900, 600)
        try:
            ttk.Style().theme_use("vista" if sys.platform.startswith("win") else "clam")
        except tk.TclError:
            pass

        self.work = user_dir()
        try:
            self.ex_dir = prepare_examples(self.work)
        except OSError:
            self.ex_dir = examples_dir()
        self.aircraft = tk.StringVar(value=str(self.ex_dir / "light_aircraft.json"))
        self.outdir = tk.StringVar(value=str(self.work / "results"))

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Самолёт (JSON):").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.aircraft).grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(top, text="Открыть…", command=self.choose_aircraft).grid(row=0, column=2)
        self.ex_box = ttk.Combobox(top, state="readonly", width=24,
                                   values=sorted(p.name for p in self.ex_dir.glob("*.json")))
        self.ex_box.set("Примеры…")
        self.ex_box.bind("<<ComboboxSelected>>", lambda e: self.aircraft.set(str(self.ex_dir / self.ex_box.get())))
        self.ex_box.grid(row=0, column=3, padx=4)
        ttk.Button(top, text="Править", command=lambda: open_path(self.aircraft.get())).grid(row=0, column=4)
        ttk.Label(top, text="Папка результатов:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(top, textvariable=self.outdir).grid(row=1, column=1, sticky="we", padx=4, pady=(6, 0))
        ttk.Button(top, text="Выбрать…", command=self.choose_out).grid(row=1, column=2, pady=(6, 0))
        ttk.Button(top, text="Открыть папку", command=lambda: self._open_dir(self.outdir.get())).grid(
            row=1, column=3, pady=(6, 0), sticky="w", padx=4)
        top.columnconfigure(1, weight=1)

        pan = ttk.PanedWindow(root, orient="vertical")
        pan.pack(fill="both", expand=True, padx=8)
        nb = self.nb = ttk.Notebook(pan)
        pan.add(nb, weight=3)
        self._tab_aircraft(nb)
        self._tab_airfoils(nb)
        self._tab_pyro(nb)

        logf = ttk.Frame(pan)
        pan.add(logf, weight=2)
        self.log = tk.Text(logf, height=12, wrap="word", font=("Consolas", 9))
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        bottom = ttk.Frame(root, padding=(8, 4))
        bottom.pack(fill="x")
        self.status = tk.StringVar(value=f"Рабочая папка: {self.work}")
        ttk.Label(bottom, textvariable=self.status).pack(side="left")
        self.pb = ttk.Progressbar(bottom, mode="indeterminate", length=180)
        self.pb.pack(side="right")
        self.root.after(100, self._poll)
        self._print(f"AeroCalc {__version__}. Примеры скопированы в {self.ex_dir}\n"
                    "Выберите самолёт и нажмите нужный расчёт. Отчёты открываются в браузере.\n")

    # ------------------------------------------------------------------ вкладки
    def _tab_aircraft(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="Расчёты самолёта")
        g = ttk.LabelFrame(f, text="Полный расчёт", padding=8)
        g.pack(fill="x")
        self.quick = tk.BooleanVar(value=False)
        ttk.Button(g, text="▶ Полный расчёт всех параметров", command=self.run_analyze).pack(side="left")
        ttk.Checkbutton(g, text="быстрый пиростарт (40 испытаний)", variable=self.quick).pack(side="left", padx=10)
        ttk.Label(g, text="аэродинамика, профиль, ЛТХ, сваливание, V-n, МКЭ, флаттер, усталость, "
                          "устойчивость, ЭДСУ, ветер и порывы, винт, шасси, пиростарт", wraplength=420,
                  foreground="#555").pack(side="left", padx=10)

        g = ttk.LabelFrame(f, text="Отдельные расчёты", padding=8)
        g.pack(fill="x", pady=8)
        ttk.Button(g, text="3D: CFD, МКЭ, ветер", command=self.run_flow).grid(row=0, column=0, sticky="we")
        ttk.Button(g, text="Экспорт в ANSYS", command=self.run_ansys).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Button(g, text="Проверить исходные данные", command=self.run_check).grid(row=0, column=2, sticky="we")
        ttk.Button(g, text="Ветер и порывы", command=self.run_wind).grid(row=0, column=3, sticky="we", padx=6)
        ttk.Label(g, text="Подбор диаметра винта, цель:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.goal = ttk.Combobox(g, state="readonly", values=list(GOALS), width=26)
        self.goal.set(next(iter(GOALS)))
        self.goal.grid(row=1, column=1, sticky="w", padx=6, pady=(8, 0))
        self.apply_d = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="записать в файл", variable=self.apply_d).grid(row=1, column=2, sticky="w",
                                                                              pady=(8, 0))
        ttk.Button(g, text="Подобрать винт", command=self.run_prop).grid(row=1, column=3, padx=6, pady=(8, 0))

        g = ttk.LabelFrame(f, text="Изменить параметры (ключ=значение, через пробел)", padding=8)
        g.pack(fill="x")
        self.edit = tk.StringVar(value="propulsion.prop_diameter=1.8 htail.arm=4.6")
        ttk.Entry(g, textvariable=self.edit).pack(side="left", fill="x", expand=True)
        ttk.Button(g, text="Записать", command=self.run_edit).pack(side="left", padx=6)

    def _tab_airfoils(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="Профили крыла")
        s = ttk.Frame(f)
        s.pack(fill="x")
        self.af_q = tk.StringVar()
        self.af_t = (tk.StringVar(value="0"), tk.StringVar(value="30"))
        self.af_c = (tk.StringVar(value="-5"), tk.StringVar(value="15"))
        ttk.Label(s, text="Поиск:").pack(side="left")
        e = ttk.Entry(s, textvariable=self.af_q, width=18)
        e.pack(side="left", padx=4)
        e.bind("<Return>", lambda ev: self.af_search())
        for lbl, (a, b) in (("толщина, %", self.af_t), ("кривизна, %", self.af_c)):
            ttk.Label(s, text=lbl).pack(side="left", padx=(8, 2))
            ttk.Entry(s, textvariable=a, width=5).pack(side="left")
            ttk.Label(s, text="…").pack(side="left")
            ttk.Entry(s, textvariable=b, width=5).pack(side="left")
        ttk.Label(s, text="Re").pack(side="left", padx=(8, 2))
        self.af_re = ttk.Combobox(s, values=RE_LIST, width=9, state="readonly")
        self.af_re.set("200000")
        self.af_re.pack(side="left")
        self.af_sort = ttk.Combobox(s, values=list(SORTS), width=10, state="readonly")
        self.af_sort.set("Cl/Cd max")
        self.af_sort.pack(side="left", padx=4)
        ttk.Button(s, text="Найти", command=self.af_search).pack(side="left", padx=4)

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, pady=6)
        cols = ("name", "t", "c", "clmax", "ld", "cdmin", "title")
        heads = ("Профиль", "t, %", "f, %", "Cl max", "Cl/Cd max", "Cd min", "Описание")
        self.tree = ttk.Treeview(body, columns=cols, show="headings", selectmode="extended", height=12)
        for c, h, w in zip(cols, heads, (90, 55, 55, 60, 75, 65, 260)):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c in ("name", "title") else "e")
        sb = ttk.Scrollbar(body, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.af_preview())
        self.tree.bind("<Double-1>", lambda e: self.af_info())
        right = ttk.Frame(body, padding=(8, 0))
        right.pack(side="left", fill="y")
        self.canvas = tk.Canvas(right, width=320, height=120, bg="white", highlightthickness=1)
        self.canvas.pack()
        self.af_label = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.af_label, wraplength=320).pack(anchor="w", pady=4)
        for txt, cmd in (("Поляры при 5 Re (HTML)", self.af_info),
                         ("Сравнить выбранные (до 6)", self.af_compare),
                         ("Поставить на крыло самолёта", self.af_use),
                         ("Открыть полный каталог", self.af_catalog),
                         ("Свой профиль из файла .dat…", self.af_dat)):
            ttk.Button(right, text=txt, command=cmd).pack(fill="x", pady=2)
        self.root.after(200, self.af_search)

    def _tab_pyro(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="Пиростарт")
        ttk.Label(f, text="Исходные данные старта (JSON пиростарта или модель самолёта со стартом с направляющей):"
                  ).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=4)
        self.pyro_cfg = tk.StringVar(value=str(self.ex_dir / "pyro_uav.json"))
        ttk.Entry(row, textvariable=self.pyro_cfg).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Открыть…", command=lambda: self._choose(self.pyro_cfg)).pack(side="left", padx=4)
        ttk.Button(row, text="Править", command=lambda: open_path(self.pyro_cfg.get())).pack(side="left")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=6)
        self.pyro_quick = tk.BooleanVar(value=False)
        ttk.Button(row, text="▶ Расчёт пиростарта", command=self.run_pyro).pack(side="left")
        ttk.Checkbutton(row, text="быстрый (≤ 40 испытаний)", variable=self.pyro_quick).pack(side="left", padx=8)
        ttk.Button(row, text="Создать из модели самолёта", command=self.run_pyro_init).pack(side="left", padx=8)
        ttk.Button(row, text="Ускоритель по температурам", command=self.run_pyro_motor).pack(side="left")

    # ------------------------------------------------------------------ запуск команд
    def _print(self, s):
        self.log.insert("end", s)
        self.log.see("end")

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self._print(val)
                elif kind == "done":
                    code, then = val
                    self.busy = False
                    self.pb.stop()
                    self.status.set("Готово" if code == 0 else "Ошибка — см. журнал")
                    if code == 0 and then:
                        then()
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def run(self, argv: list[str], title: str, then=None):
        if self.busy:
            messagebox.showinfo("AeroCalc", "Дождитесь окончания текущего расчёта.")
            return
        self.busy = True
        self.status.set(title + "…")
        self.pb.start(12)
        self._print(f"\n=== {title} ===\n")

        def work():
            from .cli import main
            w = _QueueWriter(self.q)
            code = 1
            try:
                with redirect_stdout(w), redirect_stderr(w):
                    code = main(argv) or 0
            except SystemExit as e:                               # argparse
                code = e.code if isinstance(e.code, int) else 2
            except Exception:                                     # noqa: BLE001 — показать ошибку в журнале
                self.q.put(("log", traceback.format_exc()))
                code = 1
            self.q.put(("done", (code, then)))

        threading.Thread(target=work, daemon=True).start()

    def _ac(self) -> str | None:
        p = self.aircraft.get().strip()
        if not p or not Path(p).is_file():
            messagebox.showwarning("AeroCalc", "Выберите файл самолёта (JSON).")
            return None
        return p

    def _out(self, sub: str) -> Path:
        stem = Path(self.aircraft.get()).stem or "aircraft"
        return Path(self.outdir.get()) / stem / sub

    def run_analyze(self):
        if (ac := self._ac()):
            out = self._out("analysis")
            argv = ["analyze", ac, "-o", str(out)] + (["--quick"] if self.quick.get() else [])
            self.run(argv, "Полный расчёт", lambda: open_path(out / "report.html"))

    def run_flow(self):
        if (ac := self._ac()):
            out = self._out("flow")
            self.run(["flow", ac, "-o", str(out)], "3D-обтекание", lambda: open_path(out / "viewer.html"))

    def run_wind(self):
        if (ac := self._ac()):
            out = self._out("wind")
            self.run(["wind", ac, "-o", str(out)], "Ветер, порывы, турбулентность",
                     lambda: (open_path(out / "report.html"), open_path(out / "viewer.html")))

    def run_ansys(self):
        if (ac := self._ac()):
            out = self._out("ansys")
            self.run(["ansys", ac, "-o", str(out)], "Экспорт ANSYS", lambda: self._open_dir(out))

    def run_check(self):
        if (ac := self._ac()):
            self.run(["check", ac], "Проверка исходных данных")

    def run_prop(self):
        if (ac := self._ac()):
            argv = ["prop-size", ac, "--goal", GOALS[self.goal.get()]] + (["--apply"] if self.apply_d.get() else [])
            self.run(argv, "Подбор диаметра винта")

    def run_edit(self):
        if (ac := self._ac()):
            items = self.edit.get().split()
            if items:
                self.run(["edit", ac] + items, "Изменение параметров")

    def run_pyro(self):
        cfg = self.pyro_cfg.get().strip()
        if not Path(cfg).is_file():
            messagebox.showwarning("AeroCalc", "Выберите исходные данные пиростарта.")
            return
        out = Path(self.outdir.get()) / Path(cfg).stem / "pyro"
        argv = ["pyro", cfg, "-o", str(out)] + (["--quick"] if self.pyro_quick.get() else [])
        self.run(argv, "Пиростарт", lambda: open_path(out / "pyro_report.html"))

    def run_pyro_init(self):
        if (ac := self._ac()):
            dst = Path(ac).with_name(Path(ac).stem + "_pyro.json")
            self.run(["pyro-init", ac, "-o", str(dst), "--grain"], "Исходные данные пиростарта",
                     lambda: self.pyro_cfg.set(str(dst)))

    def run_pyro_motor(self):
        cfg = self.pyro_cfg.get().strip()
        if Path(cfg).is_file():
            self.run(["pyro-motor", cfg], "Ускоритель по температурам заряда")

    # ------------------------------------------------------------------ профили
    def af_search(self):
        from .airfoil_catalog import ranked
        try:
            t = [float(v.get()) / 100 for v in self.af_t]
            c = [float(v.get()) / 100 for v in self.af_c]
        except ValueError:
            messagebox.showwarning("AeroCalc", "Толщина и кривизна — числа в % хорды.")
            return
        rows = ranked(self.af_q.get().strip(), t[0], t[1], c[0], c[1], float(self.af_re.get()),
                      SORTS[self.af_sort.get()], 400)
        self.tree.delete(*self.tree.get_children())
        for r in rows:
            def fmt(v, f):
                return "" if v is None else format(v, f)
            self.tree.insert("", "end", iid=r["name"], values=(
                r["name"], fmt(r["thickness"] * 100, ".1f"), fmt(r["camber"] * 100, ".2f"),
                fmt(r.get("cl_max"), ".2f"), fmt(r.get("ld_max"), ".0f"), fmt(r.get("cd_min"), ".4f"), r["title"]))
        self.status.set(f"Найдено профилей: {len(rows)}" + (" (показаны первые 400)" if len(rows) >= 400 else ""))

    def _selected(self) -> list[str]:
        return list(self.tree.selection())

    def af_preview(self):
        from .airfoils import get_airfoil
        sel = self._selected()
        if not sel:
            return
        af = get_airfoil(sel[0])
        x, y = af.coords(80)
        cv, W, H = self.canvas, 320, 120
        cv.delete("all")
        k = (W - 20)
        pts = []
        for xi, yi in zip(x, y):
            pts += [10 + xi * k, H / 2 - yi * k]
        cv.create_line(*pts, fill="#1f4e9c", width=2)
        cv.create_line(10, H / 2, W - 10, H / 2, fill="#bbb", dash=(3, 3))
        p = af.properties()
        self.af_label.set(f"{af.name}: {af.title}\nt = {p['thickness'] * 100:.1f}% при x = {p['x_thickness']:.2f}, "
                          f"f = {p['camber'] * 100:.2f}% при x = {p['x_camber']:.2f}")

    def af_info(self):
        sel = self._selected()
        if sel:
            out = Path(self.outdir.get()) / "airfoils"
            self.run(["airfoil-info", sel[0], "-o", str(out)], f"Профиль {sel[0]}",
                     lambda: open_path(out / f"{sel[0]}.html"))

    def af_compare(self):
        sel = self._selected()[:6]
        if len(sel) < 2:
            messagebox.showinfo("AeroCalc", "Выделите 2–6 профилей (Ctrl+щелчок).")
            return
        out = Path(self.outdir.get()) / "airfoils" / "compare.html"
        self.run(["airfoil-compare", *sel, "--re", self.af_re.get(), "-o", str(out)], "Сравнение профилей",
                 lambda: open_path(out))

    def af_use(self, name: str | None = None):
        sel = [name] if name else self._selected()
        if not sel or not (ac := self._ac()):
            return
        if messagebox.askyesno("AeroCalc", f"Поставить профиль {Path(sel[0]).name} на крыло в файле\n{ac}?"):
            self.run(["airfoil-use", ac, sel[0]], "Профиль на крыло")

    def af_catalog(self):
        out = Path(self.outdir.get()) / "airfoils" / "airfoil_catalog.html"
        self.run(["airfoil-catalog", "-o", str(out)], "Каталог профилей", lambda: open_path(out))

    def af_dat(self):
        p = filedialog.askopenfilename(title="Файл профиля", filetypes=[("Профиль", "*.dat *.txt"), ("Все", "*.*")])
        if p:
            self.af_use(p)

    # ------------------------------------------------------------------ прочее
    def _choose(self, var):
        p = filedialog.askopenfilename(initialdir=str(Path(var.get()).parent),
                                       filetypes=[("JSON", "*.json"), ("Все", "*.*")])
        if p:
            var.set(p)

    def choose_aircraft(self):
        self._choose(self.aircraft)

    def choose_out(self):
        p = filedialog.askdirectory(initialdir=self.outdir.get())
        if p:
            self.outdir.set(p)

    def _open_dir(self, p):
        Path(p).mkdir(parents=True, exist_ok=True)
        open_path(p)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
