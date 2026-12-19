"""Сервер оболочки AeroCalc для Windows (и других ОС): локальный HTTP на 127.0.0.1 для окна программы.

Окно (WebView2 через pywebview или браузер) загружает интерфейс с адреса http://127.0.0.1:<порт>/t/<токен>/.
Случайный токен в пути и проверка заголовка Host защищают от обращений других сайтов и программ.
Расчёты выполняются теми же командами, что и в консоли (aerocalc.cli.main), по очереди, с журналом.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import mimetypes
import os
import re
import secrets
import subprocess
import sys
import threading
import traceback
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__
from .paths import app_root, prepare_examples, user_dir
from .projects import STATUSES

DATA = Path(__file__).resolve().parent / "data"
MAX_BODY = 60 * 1024 * 1024
CALCS = {"analyze", "flow", "wind", "prop-size", "pyro", "pyro-init", "pyro-motor", "ansys", "launch",
         "airfoil-info", "airfoil-compare", "airfoil-catalog", "check", "edit"}


class Job:
    def __init__(self, jid: str, argv: list[str], title: str, out: Path | None):
        self.id, self.argv, self.title, self.out = jid, argv, title, out
        self.log: list[str] = []
        self.status = "queued"
        self.code = None
        self.started = dt.datetime.now().isoformat(timespec="seconds")
        self.finished = None

    def write(self, s):
        if s:
            self.log.append(s)

    def info(self, frm: int = 0, root: Path | None = None) -> dict:
        text = "".join(self.log)
        out = []
        if self.out is not None and self.status == "done" and self.out.exists():
            base = self.out if self.out.is_dir() else self.out.parent
            files = sorted(base.glob("*.html")) if self.out.is_dir() else [self.out]
            order = {"report.html": 0, "viewer.html": 1, "pyro_report.html": 2}
            for f in sorted(files, key=lambda p: (order.get(p.name, 9), p.name)):
                out.append({"name": f.name, "path": str(f), "url": file_url(f, root)})
        return {"id": self.id, "title": self.title, "status": self.status, "code": self.code,
                "log": text[frm:], "pos": len(text), "outputs": out, "dir": str(self.out) if self.out else None,
                "started": self.started, "finished": self.finished}


class _W(io.TextIOBase):
    def __init__(self, job):
        self.job = job

    def write(self, s):
        self.job.write(s)
        return len(s)


def file_url(path: Path, root: Path | None) -> str | None:
    try:
        rel = Path(path).resolve().relative_to(Path(root).resolve())
    except (ValueError, TypeError):
        return None
    return "files/" + "/".join(rel.parts)


class App:
    """Состояние оболочки: рабочая папка, задания, недавние файлы, окно (для диалогов)."""

    def __init__(self, workdir: Path | None = None):
        self.work = Path(workdir or user_dir())
        self.work.mkdir(parents=True, exist_ok=True)
        try:
            self.examples = prepare_examples(self.work)
        except OSError:
            self.examples = app_root() / "examples"
        (self.work / "results").mkdir(exist_ok=True)
        self.projects = self.work / "projects"            # проекты в рабочей папке (их файлы видны окну)
        os.environ["AEROCALC_HOME"] = str(self.projects)
        self.token = secrets.token_urlsafe(18)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.queue: list[Job] = []
        self.cv = threading.Condition()
        self.window = None                   # окно pywebview (диалоги открытия/сохранения)
        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------------ задания
    def submit(self, argv, title, out) -> Job:
        jid = dt.datetime.now().strftime("%H%M%S") + secrets.token_hex(2)
        j = Job(jid, argv, title, out)
        self.jobs[jid] = j
        with self.cv:
            self.queue.append(j)
            self.cv.notify()
        return j

    def _worker(self):
        from .cli import main
        while True:
            with self.cv:
                while not self.queue:
                    self.cv.wait()
                j = self.queue.pop(0)
            j.status = "running"
            w = _W(j)
            try:
                with redirect_stdout(w), redirect_stderr(w):
                    j.code = main(j.argv) or 0
            except SystemExit as e:
                j.code = e.code if isinstance(e.code, int) else 2
            except Exception:                                   # noqa: BLE001 — ошибка в журнал
                j.write(traceback.format_exc())
                j.code = 1
            j.status = "done" if j.code == 0 else "error"
            j.finished = dt.datetime.now().isoformat(timespec="seconds")

    # ------------------------------------------------------------------ файлы
    def recent(self) -> list[str]:
        f = self.work / ".recent.json"
        try:
            lst = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            lst = []
        return [p for p in lst if Path(p).exists()][:12]

    def add_recent(self, path):
        lst = [str(Path(path).resolve())] + [p for p in self.recent() if p != str(Path(path).resolve())]
        (self.work / ".recent.json").write_text(json.dumps(lst[:12], ensure_ascii=False), encoding="utf-8")

    def out_dir(self, src: str, sub: str) -> Path:
        stem = re.sub(r"[^\w\-]+", "_", Path(src).stem)[:60] or "aircraft"
        ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        return self.work / "results" / stem / f"{sub}-{ts}"

    def results(self) -> list[dict]:
        rows = []
        for d in sorted((self.work / "results").glob("*/*"), key=lambda p: p.stat().st_mtime, reverse=True)[:60]:
            if d.is_dir():
                files = sorted(d.glob("*.html"))
                if files:
                    rows.append({"aircraft": d.parent.name, "run": d.name, "dir": str(d),
                                 "time": dt.datetime.fromtimestamp(d.stat().st_mtime).strftime("%d.%m.%Y %H:%M"),
                                 "files": [{"name": f.name, "url": file_url(f, self.work)} for f in files]})
        return rows


def _rel(p: str, old_dir: Path, new_dir: Path) -> str:
    q = Path(p)
    if q.is_absolute() or not p:
        return p
    src = (old_dir / q).resolve()
    if not src.exists():
        return p
    try:
        return os.path.relpath(src, new_dir).replace("\\", "/")
    except ValueError:                                         # другой диск Windows
        return str(src)


def relocate_paths(data: dict, old: str | None, new: Path) -> bool:
    """При «Сохранить как» в другую папку пересчитать относительные пути к 3D-моделям, профилям, самолёту."""
    if not old:
        return False
    od, nd = Path(old).resolve().parent, Path(new).resolve().parent
    if od == nd:
        return False
    changed = False
    for c in data.get("components") or []:
        if isinstance(c, dict) and c.get("file") and not c.get("data"):
            v = _rel(c["file"], od, nd)
            changed |= v != c["file"]
            c["file"] = v
    w = data.get("wing")
    if isinstance(w, dict) and isinstance(w.get("airfoil"), str) and w["airfoil"].lower().endswith((".dat", ".txt")):
        v = _rel(w["airfoil"], od, nd)
        changed |= v != w["airfoil"]
        w["airfoil"] = v
    if isinstance(data.get("aircraft_file"), str):
        v = _rel(data["aircraft_file"], od, nd)
        changed |= v != data["aircraft_file"]
        data["aircraft_file"] = v
    return changed


def kind_of(data: dict) -> str:
    if "wing" in data or "fuselage" in data:
        return "aircraft"
    if "motor" in data or "launcher" in data or "aircraft" in data or "aircraft_file" in data:
        return "pyro"
    return "unknown"


def _base(path) -> Path | None:
    return Path(path).resolve().parent if path else None


def quick_summary(data: dict, base_dir=None) -> dict:
    """Проверка исходных данных и основные производные параметры (быстро, без полного расчёта)."""
    from .aerodynamics import Aerodynamics
    from .atmosphere import isa
    from .model import Aircraft
    from .units import G0, KT
    ac = Aircraft.from_dict(data, base_dir)
    out = {"errors": [], "warnings": []}
    try:
        out["warnings"] = ac.validate()
    except ValueError as e:
        out["errors"] = [s.strip() for s in str(e).split(";") if s.strip()]
        return out
    a = Aerodynamics(ac)
    rho = isa(0.0).rho
    W = ac.mass.mtow * G0
    vs = lambda cfg, m: (2 * m * G0 / (rho * ac.wing.area * a.clmax(cfg))) ** 0.5 / KT
    pf = a.pf
    out["derived"] = [
        ["Удлинение крыла", round(pf.b ** 2 / pf.S, 2), ""], ["САХ", round(pf.mac, 3), "м"],
        ["Удельная нагрузка на крыло", round(ac.mass.mtow / ac.wing.area, 1), "кг/м²"],
        ["VS чистое / посадочное", f"{vs('clean', ac.mass.mtow):.0f} / {vs('landing', ac.mass.mlw):.0f}", "kt"],
        ["CLmax чистое / посадка", f"{a.clmax('clean'):.2f} / {a.clmax('landing'):.2f}", ""],
        ["CD0 (крейсер)", round(float(a.cd0(0.3, ac.operations.cruise_altitude_m)), 4), ""],
    ]
    if ac.propulsion.type == "propeller":
        out["derived"].append(["Энерговооружённость", round(ac.propulsion.power_kW * ac.propulsion.engines /
                                                             ac.mass.mtow, 3), "кВт/кг"])
    else:
        out["derived"].append(["Тяговооружённость", round(ac.propulsion.thrust_static_N * ac.propulsion.engines / W, 3), ""])
    return out


MODEL_FACES_MAX = 60000            # больше — сохраняется упрощённая копия (панельный метод, просмотр)
_UNIT_K = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "ft": 0.3048}


def _guess_units(span: float) -> str:
    """Единицы CAD-модели по габариту в «метрах»: 1500 «м» — это почти наверняка миллиметры."""
    if span > 400:
        return "mm"
    if span > 60:
        return "cm"
    return "m"


def _props(m) -> dict:
    p = m.properties(0)
    keep = ("length_m", "wetted_area_m2", "volume_m3", "max_section_area_m2", "equivalent_diameter_m",
            "fineness", "bbox_min", "bbox_max", "n_faces", "n_vertices", "closed")
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in p.items() if k in keep}


def model_upload(app: "App", name: str, data_b64: str, aircraft_path: str | None, units: str | None) -> dict:
    """Сохранить загруженный STL/OBJ рядом с файлом самолёта (папка models) и описать его."""
    import base64
    from .mesh import load_mesh, save_stl
    raw = base64.b64decode(data_b64)
    fn = re.sub(r"[^\w.\-]+", "_", Path(name).name) or "model.stl"
    ext = Path(fn).suffix.lower().lstrip(".")
    if ext not in ("stl", "obj"):
        raise ValueError("поддерживаются файлы STL и OBJ")
    m0 = load_mesh(raw, ext, Path(fn).stem, "m")            # проверка файла и габарит в исходных единицах
    lo, hi = m0.bounds()
    span = float((hi - lo).max())
    units = units if units in _UNIT_K else _guess_units(span)
    folder = (Path(aircraft_path).resolve().parent if aircraft_path else app.work) / "models"
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / fn
    k = 2
    while dst.exists() and dst.read_bytes() != raw:
        dst = folder / f"{Path(fn).stem}_{k}.{ext}"
        k += 1
    dst.write_bytes(raw)
    note = []
    m = load_mesh(raw, ext, Path(fn).stem, units)
    if len(m.faces) > MODEL_FACES_MAX:
        simp = m.decimated(MODEL_FACES_MAX)
        sdst = dst.with_name(dst.stem + "_simplified.stl")
        k = _UNIT_K[units]
        save_stl([simp.copy(vertices=simp.vertices / k)], sdst)   # в исходных единицах
        note.append(f"модель упрощена с {len(m.faces)} до {len(simp.faces)} граней (оригинал сохранён: {dst.name})")
        dst, m = sdst, simp
    rel = os.path.relpath(dst, Path(aircraft_path).resolve().parent).replace("\\", "/") if aircraft_path else str(dst)
    if units != "m":
        note.append(f"единицы определены как «{units}» по габариту {span:.0f} — проверьте")
    return {"file": rel, "abs": str(dst), "units": units, "name": Path(fn).stem.replace("_", " "),
            "format": "stl" if dst.suffix.lower() == ".stl" else ext, "props": _props(m), "notes": note}


def _component_mesh(c: dict, base_dir):
    from .model import Aircraft
    ac = Aircraft.from_dict({"components": [dict(c, mirror_y=False)]}, base_dir)
    from .mesh import components_meshes
    return components_meshes(ac)[0]


def model_props(c: dict, base_dir) -> dict:
    return _props(_component_mesh(c, base_dir))


def model_place(data: dict, index: int, preset: str, base_dir) -> dict:
    """Положение модели по шаблону: под крылом (пара), под фюзеляжем, на конце крыла, в начале координат."""
    import numpy as np
    from .mesh import aircraft_meshes
    from .model import Aircraft
    c = dict(data["components"][index])
    c["position"] = [0.0, 0.0, 0.0]
    m = _component_mesh(c, base_dir)
    lo, hi = m.bounds()
    ctr, size = (lo + hi) / 2, hi - lo
    ac = Aircraft.from_dict({k: v for k, v in data.items() if k != "components"}, base_dir)
    ms = {x.kind: x for x in aircraft_meshes(ac)}
    mirror = False
    if preset in ("wing", "tip") and "wing" in ms:
        w = ms["wing"].vertices
        semi = float(w[:, 1].max())
        y0 = semi * (0.4 if preset == "wing" else 0.98)
        sel = w[np.abs(w[:, 1] - y0) < max(0.04 * semi, 0.05)]
        if not len(sel):
            sel = w
        x_le, x_te = float(sel[:, 0].min()), float(sel[:, 0].max())
        zmin = float(sel[:, 2].min())
        if preset == "wing":
            target = np.array([(x_le + x_te) / 2 - 0.1 * (x_te - x_le), y0, zmin - 0.15 - size[2] / 2])
        else:
            target = np.array([(x_le + x_te) / 2, semi + size[1] / 2, float(sel[:, 2].mean())])
        mirror = True
    elif preset == "fuselage" and "body" in ms:
        f = ms["body"].vertices
        x_mid = float(np.median(f[:, 0]))
        sel = f[np.abs(f[:, 0] - x_mid) < 0.1 * float(np.ptp(f[:, 0]))]
        target = np.array([x_mid, 0.0, float(sel[:, 2].min()) - 0.1 - size[2] / 2])
    elif preset == "nose" and "body" in ms:
        f = ms["body"].vertices
        target = np.array([float(f[:, 0].min()) - size[0] / 2, 0.0, float(np.median(f[:, 2]))])
    else:
        target = np.zeros(3)
    pos = [round(float(v), 3) for v in target - ctr]
    return {"position": pos, "mirror_y": mirror if preset in ("wing", "tip") else bool(c.get("mirror_y"))}


def _b64(a, dt) -> str:
    import base64
    import numpy as np
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode()


def preview_meshes(data: dict, base_dir) -> dict:
    """Сетки самолёта и 3D-моделей для предпросмотра в окне (float32/uint32 в base64)."""
    from .mesh import aircraft_meshes, components_meshes
    from .model import Aircraft
    ac = Aircraft.from_dict(data, base_dir)
    out, errors = [], []
    for m in aircraft_meshes(ac):
        out.append({"name": m.name, "kind": m.kind, "comp": -1, "v": _b64(m.vertices, "<f4"), "f": _b64(m.faces, "<u4")})
    comps = list(ac.components)
    ac.components = []
    for i, c in enumerate(comps):
        ac.components = [c]
        try:
            for m in components_meshes(ac):
                m = m.decimated(20000)
                out.append({"name": m.name, "kind": "component", "comp": i, "v": _b64(m.vertices, "<f4"),
                            "f": _b64(m.faces, "<u4")})
        except (OSError, ValueError) as e:
            errors.append(f"{c.name}: {e}")
    return {"meshes": out, "errors": errors}


class Handler(BaseHTTPRequestHandler):
    app: App = None
    server_version = f"AeroCalc/{__version__}"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        data = body if isinstance(body, bytes) else (
            body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BODY:
            raise ValueError("слишком большой запрос")
        return json.loads(self.rfile.read(n) or b"{}")

    def _host_ok(self) -> bool:
        h = (self.headers.get("Host") or "").split(":")[0]
        return h in ("127.0.0.1", "localhost")

    def _route(self, method):
        app = self.app
        if not self._host_ok():
            return self._send(403, {"error": "доступ только с этого компьютера"})
        u = urlparse(self.path)
        parts = [unquote(p) for p in u.path.split("/") if p]
        if len(parts) < 2 or parts[0] != "t" or not secrets.compare_digest(parts[1], app.token):
            return self._send(404, {"error": "не найдено"})
        parts = parts[2:]
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if method == "GET" and not parts:
                html = (DATA / "app.html").read_text(encoding="utf-8")
                return self._send(200, html.replace("__VERSION__", __version__), "text/html; charset=utf-8")
            if parts and parts[0] == "files" and method == "GET":
                return self._file(parts[1:])
            if not parts or parts[0] != "app":
                return self._send(404, {"error": "не найдено"})
            return self._api(method, parts[1:], q)
        except FileNotFoundError as e:
            return self._send(404, {"error": f"файл не найден: {e}"})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._send(500, {"error": str(e)})

    def _file(self, rel):
        base = self.app.work.resolve()
        p = (base / Path(*rel)).resolve() if rel else base
        if base not in p.parents and p != base:
            return self._send(403, {"error": "вне рабочей папки"})
        if not p.is_file():
            return self._send(404, {"error": "нет файла"})
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or p.suffix in (".json", ".csv"):
            ctype += "; charset=utf-8"
        return self._send(200, p.read_bytes(), ctype)

    def _api(self, method, p, q):
        app = self.app
        ep = "/".join(p)
        if method == "GET" and ep == "info":
            ex = []
            for f in sorted(app.examples.glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                k = kind_of(d)
                ex.append({"path": str(f), "file": f.name, "kind": k,
                           "name": d.get("name") or (d.get("aircraft") or {}).get("name") or f.stem,
                           "description": d.get("description", "")})
            return self._send(200, {"version": __version__, "workdir": str(app.work), "examples": ex,
                                    "recent": app.recent(), "native": app.window is not None, "statuses": list(STATUSES),
                                    "platform": sys.platform})
        if method == "GET" and ep == "schema":
            return self._send(200, (DATA / "form_schema.json").read_bytes())
        if method == "POST" and ep == "open":
            path = Path(self._body()["path"])
            d = json.loads(path.read_text(encoding="utf-8"))
            app.add_recent(path)
            return self._send(200, {"path": str(path.resolve()), "data": d, "kind": kind_of(d)})
        if method == "POST" and ep == "save":
            b = self._body()
            path = Path(b["path"])
            if path.suffix.lower() not in (".json", ".aerocalc"):
                path = path.with_suffix(".json")
            data = b["data"]
            moved = relocate_paths(data, b.get("from"), path)
            if kind_of(data) == "aircraft":
                from .model import Aircraft
                Aircraft.from_dict(data, path.resolve().parent)  # проверка структуры
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            app.add_recent(path)
            return self._send(200, {"path": str(path.resolve()), "data": data if moved else None})
        if method == "POST" and ep == "check":
            b = self._body()
            return self._send(200, quick_summary(b["data"], _base(b.get("path"))))
        if method == "POST" and ep == "new":
            from .model import Aircraft
            return self._send(200, {"data": Aircraft(name=self._body().get("name") or "Новый самолёт").to_dict()})
        if method == "POST" and ep == "run":
            b = self._body()
            cmd = b["cmd"]
            if cmd not in CALCS:
                raise ValueError(f"неизвестный расчёт: {cmd}")
            src = b.get("path") or ""
            args = [str(x) for x in b.get("args", [])]
            out = None
            argv = [cmd]
            if cmd in ("analyze", "flow", "wind", "ansys", "pyro", "launch"):
                out = app.out_dir(src, cmd)
                argv += [src, "-o", str(out)] + args
            elif cmd == "pyro-init":
                out = Path(src).with_name(Path(src).stem + "_pyro.json")
                argv += [src, "-o", str(out)] + args
            elif cmd in ("prop-size", "pyro-motor", "check", "edit"):
                argv += [src] + args
            elif cmd == "airfoil-info":
                out = app.work / "results" / "_airfoils"
                argv += args + ["-o", str(out)]
            elif cmd == "airfoil-compare":
                out = app.work / "results" / "_airfoils" / f"compare-{dt.datetime.now():%H%M%S}.html"
                argv += args + ["-o", str(out)]
            elif cmd == "airfoil-catalog":
                out = app.work / "results" / "_airfoils" / "airfoil_catalog.html"
                argv += ["-o", str(out)]
            if src and Path(src).suffix == ".json" and Path(src).exists():
                app.add_recent(src)
            j = app.submit(argv, b.get("title") or cmd, out)
            return self._send(200, j.info(0, app.work))
        if method == "GET" and p[:1] == ["job"] and len(p) == 2:
            j = app.jobs[p[1]]
            return self._send(200, j.info(int(q.get("from", 0)), app.work))
        if method == "GET" and ep == "jobs":
            return self._send(200, [j.info(10 ** 9, app.work) for j in list(app.jobs.values())[::-1][:30]])
        if method == "GET" and ep == "results":
            return self._send(200, app.results())
        if method == "POST" and ep == "reveal":
            path = Path(self._body()["path"])
            reveal(path if path.exists() else path.parent)
            return self._send(200, {"ok": True})
        if method == "POST" and ep == "external":
            path = Path(self._body()["path"])
            reveal(path)
            return self._send(200, {"ok": True})
        if method == "POST" and ep == "dialog":
            return self._send(200, self._dialog(self._body()))
        # ---------------- 3D-модели
        if method == "POST" and ep == "model-upload":
            b = self._body()
            return self._send(200, model_upload(app, b["name"], b["data"], b.get("path"), b.get("units")))
        if method == "POST" and ep == "model-props":
            b = self._body()
            return self._send(200, model_props(b["component"], _base(b.get("path"))))
        if method == "POST" and ep == "model-place":
            b = self._body()
            return self._send(200, model_place(b["data"], int(b["index"]), b["preset"], _base(b.get("path"))))
        if method == "POST" and ep == "preview":
            b = self._body()
            return self._send(200, preview_meshes(b["data"], _base(b.get("path"))))
        # ---------------- профили
        if method == "GET" and ep == "airfoils":
            from .airfoil_catalog import ranked
            f = lambda k, d: float(q.get(k, d))
            rows = ranked(q.get("q", ""), f("t_min", 0) / 100, f("t_max", 100) / 100, f("c_min", -20) / 100,
                          f("c_max", 30) / 100, f("re", 2e5), q.get("sort", "ld"), int(q.get("limit", 300)))
            return self._send(200, rows)
        if method == "GET" and p[:1] == ["airfoil"] and len(p) == 2:
            from .airfoils import get_airfoil
            af = get_airfoil(p[1])
            x, y = af.coords(70)
            return self._send(200, {"name": af.name, "title": af.title, "properties": af.properties(),
                                    "x": [round(float(v), 4) for v in x], "y": [round(float(v), 4) for v in y]})
        if method == "POST" and ep == "airfoil-use":
            from .cli import airfoil_use_data
            b = self._body()
            data, info = airfoil_use_data(b["data"], b["name"], base_dir=_base(b.get("path")))
            return self._send(200, {"data": data, "re": info["re"], "title": info["title"]})
        # ---------------- проекты
        if ep == "projects" and method == "GET":
            from . import projects
            return self._send(200, projects.list_projects(app.projects))
        if ep == "projects" and method == "POST":
            from . import projects
            b = self._body()
            return self._send(200, projects.create_project(b["name"], b.get("client", ""), None,
                                                           b.get("aircraft"), app.projects, _base(b.get("path"))))
        if p[:1] == ["project"] and len(p) >= 2:
            from . import projects
            pid = p[1]
            if len(p) == 2 and method == "GET":
                m = projects.load_project(pid, app.projects)
                m["aircraft_path"] = str(app.projects / pid / "aircraft.json")
                for r in m["runs"]:
                    d = app.projects / pid / "runs" / r["id"]
                    r["files"] = [{"name": f.name, "url": file_url(f, app.work), "path": str(f)} for f in sorted(d.glob("*.html"))]
                return self._send(200, m)
            if p[2:] == ["status"] and method == "POST":
                return self._send(200, projects.set_status(pid, self._body()["status"], app.projects))
            if p[2:] == ["run"] and method == "POST":
                j = app.submit(["project", "run", pid], f"Проект {pid}: полный расчёт", None)
                return self._send(200, j.info(0, app.work))
        return self._send(404, {"error": f"нет такого запроса: {ep}"})

    def _dialog(self, b):
        """Системные диалоги Windows (через окно pywebview). Без окна — интерфейс использует свои."""
        win = self.app.window
        if win is None:
            return {"native": False}
        import webview
        kind = b.get("kind", "open")
        start = b.get("dir") or str(self.app.work)
        types = ("Исходные данные (*.json)", "Все файлы (*.*)")
        if kind == "save":
            r = win.create_file_dialog(webview.SAVE_DIALOG, directory=start, save_filename=b.get("name", "aircraft.json"),
                                       file_types=types)
        elif kind == "folder":
            r = win.create_file_dialog(webview.FOLDER_DIALOG, directory=start)
        else:
            ft = ("Профиль (*.dat;*.txt)", "Все файлы (*.*)") if b.get("filter") == "dat" else types
            r = win.create_file_dialog(webview.OPEN_DIALOG, directory=start, file_types=ft)
        if not r:
            return {"native": True, "path": None}
        return {"native": True, "path": r if isinstance(r, str) else r[0]}

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")


def reveal(path: Path):
    """Открыть файл или папку программой Windows по умолчанию (Проводник, браузер)."""
    path = Path(path)
    if sys.platform.startswith("win"):
        os.startfile(str(path))                              # noqa: S606 — локальный путь пользователя
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_server(app: App, port: int = 0):
    Handler.app = app
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/t/{app.token}/"
    return srv, url
