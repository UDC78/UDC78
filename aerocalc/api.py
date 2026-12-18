"""REST API (только стандартная библиотека) для интеграции с CRM/ERP/веб-порталом.

Эндпоинты:
  GET  /health
  GET  /api/examples                      — список шаблонов самолётов
  POST /api/analyze[?format=html]         — тело: JSON самолёта → результаты/отчёт
  POST /api/flow[?alpha=4&alpha=8]        — тело: JSON самолёта → 3D-просмотр обтекания (HTML)
  POST /api/launch                        — тело: JSON самолёта → расчёт пиростарта и оперения
  POST /api/pyro[?format=html&quick=1]    — тело: исходные данные пиростарта → расчёт/отчёт
  GET  /api/airfoils?q=naca&t_min=10&t_max=14&re=2e5&sort=ld — поиск профилей в базе
  GET  /api/airfoils/<имя>[?format=html|dat] — геометрия и поляры профиля
  POST /api/prop-size[?d_min=0.6&d_max=1.0&n=15&rpm=5000&goal=climb] — тело: JSON самолёта → подбор диаметра винта
  POST /api/model-info?format=stl&units=mm — тело: 3D-модель (base64 в поле data) → характеристики
  3D-модели в блоке components передаются только в поле data (base64), пути к файлам запрещены.
  GET  /api/projects                      — список проектов
  POST /api/projects                      — {"name", "client", "template"|"aircraft"}
  GET  /api/projects/<id>                 — карточка проекта
  POST /api/projects/<id>/run             — выполнить расчёт
  POST /api/projects/<id>/status          — {"status": "..."}
  GET  /api/projects/<id>/report          — HTML-отчёт последнего расчёта
  GET  /api/projects/<id>/viewer          — 3D-просмотр обтекания последнего расчёта
Авторизация: если задана переменная AEROCALC_API_KEY, требуется заголовок X-API-Key.
"""
from __future__ import annotations

import hmac
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__, projects
from .analysis import run_analysis
from .model import Aircraft
from .paths import examples_dir
from .report import build_html

EXAMPLES = examples_dir()
MAX_BODY = 25 * 1024 * 1024


def _no_server_files(ac: Aircraft) -> None:
    """Через API нельзя ссылаться на файлы сервера: 3D-модели — base64, профиль — NACA или имя из базы."""
    for c in ac.components:
        if c.file:
            raise ValueError("components: через API передавайте 3D-модель в поле data (base64), не file")
    af = ac.wing.airfoil
    if af.lower().endswith(".dat") or "/" in af or "\\" in af:
        raise ValueError("wing.airfoil: через API — NACA 4/5 или имя профиля из базы (GET /api/airfoils?q=...), "
                         "не путь к файлу")


def _aircraft_from_body(body: dict) -> Aircraft:
    ac = Aircraft.from_dict(body)
    _no_server_files(ac)
    ac.validate()
    return ac


class Handler(BaseHTTPRequestHandler):
    server_version = f"AeroCalc/{__version__}"
    root = None

    def log_message(self, fmt, *args):  # компактный лог
        print(f"[api] {self.address_string()} {fmt % args}")

    # ---------------------------------------------------------------- утилиты
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else (
            body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _auth(self) -> bool:
        key = os.environ.get("AEROCALC_API_KEY")
        if not key:
            return True
        if hmac.compare_digest(self.headers.get("X-API-Key", ""), key):
            return True
        self._send(401, {"error": "требуется корректный X-API-Key"})
        return False

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BODY:
            raise ValueError("слишком большой запрос")
        return json.loads(self.rfile.read(n) or b"{}")

    def _route(self, method):
        if not self._auth():
            return
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        q = parse_qs(u.query)
        try:
            if method == "GET" and parts == ["health"]:
                return self._send(200, {"status": "ok", "version": __version__})
            if method == "GET" and parts == ["api", "examples"]:
                return self._send(200, sorted(p.stem for p in EXAMPLES.glob("*.json")))
            if method == "POST" and parts == ["api", "flow"]:
                from .viewer import build_viewer_html, viewer_payload
                from .flow3d import flow_analysis
                ac = _aircraft_from_body(self._body())
                alphas = [float(x) for x in q.get("alpha", [])][:4] or None
                fl = flow_analysis(ac, alphas=alphas)
                return self._send(200, build_viewer_html(viewer_payload(ac, fl)), "text/html; charset=utf-8")
            if method == "POST" and parts == ["api", "launch"]:
                ac = _aircraft_from_body(self._body())
                if ac.launch.type == "none":
                    return self._send(400, {"error": "launch.type = none: задайте rail или ground"})
                res = run_analysis(ac, ["aero", "stability", "tail", "launch"])
                return self._send(200, {"summary": res["summary"], "warnings": res["warnings"],
                                        "tail": res["tail"], "launch": res["launch"]})
            if method == "POST" and parts == ["api", "pyro"]:
                from .pyro import PyroConfig, run_pyro
                from .pyro.report import build_pyro_html
                body = self._body()
                if body.get("aircraft_file"):
                    return self._send(400, {"error": "aircraft_file недоступен через API: передайте блок aircraft"})
                cfg = PyroConfig.from_dict(body)
                cfg.dispersion.runs = min(cfg.dispersion.runs, 1000)
                res = run_pyro(cfg, quick=q.get("quick", [""])[0] in ("1", "true"))
                if q.get("format", [""])[0] == "html":
                    return self._send(200, build_pyro_html(res), "text/html; charset=utf-8")
                return self._send(200, res)
            if method == "GET" and parts == ["api", "airfoils"]:
                from .airfoil_catalog import ranked

                def fl(k, d):
                    v = q.get(k, [""])[0]
                    return float(v) if v else d
                rows = ranked(q.get("q", [""])[0], fl("t_min", 0) / 100, fl("t_max", 100) / 100,
                              fl("camber_min", -10) / 100, fl("camber_max", 20) / 100, fl("re", 2e5),
                              q.get("sort", ["ld"])[0], int(fl("limit", 50)))
                return self._send(200, rows)
            if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "airfoils"]:
                from .airfoil_catalog import info, info_html
                from .analysis import jsonable
                from .airfoils import get_airfoil
                name = unquote(parts[2])
                if name.lower().endswith(".dat") or "/" in name or "\\" in name:
                    return self._send(400, {"error": "имя профиля из базы или NACA"})
                if q.get("format", [""])[0] == "html":
                    return self._send(200, info_html(name), "text/html; charset=utf-8")
                if q.get("format", [""])[0] == "dat":
                    return self._send(200, get_airfoil(name).dat_text(100), "text/plain; charset=utf-8")
                d = info(name)
                return self._send(200, jsonable({"properties": d["properties"], "polars": d["polars"]}))
            if method == "POST" and parts == ["api", "prop-size"]:
                from .analysis import jsonable
                from .propsize import prop_sweep
                ac = _aircraft_from_body(self._body())

                def num(k, cast=float):
                    v = q.get(k, [""])[0]
                    return cast(v) if v else None
                res = prop_sweep(ac, d_min=num("d_min"), d_max=num("d_max"), n=min(num("n", int) or 15, 60),
                                 rpm=num("rpm"), goal=q.get("goal", ["climb"])[0])
                return self._send(200, jsonable(res))
            if method == "POST" and parts == ["api", "model-info"]:
                from .mesh import load_mesh_base64
                b = self._body()
                m = load_mesh_base64(b["data"], q.get("format", [b.get("format", "stl")])[0],
                                     b.get("name", "model"), q.get("units", [b.get("units", "m")])[0])
                return self._send(200, m.properties(0))
            if method == "POST" and parts == ["api", "analyze"]:
                ac = _aircraft_from_body(self._body())
                res = run_analysis(ac)
                if q.get("format", [""])[0] == "html":
                    return self._send(200, build_html(res), "text/html; charset=utf-8")
                return self._send(200, res)
            if parts[:2] == ["api", "projects"]:
                if len(parts) == 2 and method == "GET":
                    return self._send(200, projects.list_projects(self.root))
                if len(parts) == 2 and method == "POST":
                    b = self._body()
                    tpl = b.get("template")
                    if tpl:
                        tpl = EXAMPLES / f"{Path(tpl).stem}.json"
                    if b.get("aircraft"):
                        _no_server_files(Aircraft.from_dict(b["aircraft"]))
                    meta = projects.create_project(b["name"], b.get("client", ""), tpl,
                                                   b.get("aircraft"), self.root)
                    return self._send(201, meta)
                pid = parts[2]
                if len(parts) == 3 and method == "GET":
                    return self._send(200, projects.load_project(pid, self.root))
                if parts[3:] == ["run"] and method == "POST":
                    return self._send(200, projects.run_project(pid, self.root))
                if parts[3:] == ["status"] and method == "POST":
                    return self._send(200, projects.set_status(pid, self._body()["status"], self.root))
                if parts[3:] in (["report"], ["viewer"]) and method == "GET":
                    d = projects.latest_run_dir(pid, self.root)
                    f = d / f"{parts[3]}.html" if d is not None else None
                    if f is None or not f.exists():
                        return self._send(404, {"error": "расчётов ещё нет"})
                    return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
            return self._send(404, {"error": "не найдено"})
        except FileNotFoundError as e:
            return self._send(404, {"error": str(e)})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            return self._send(400, {"error": f"некорректные данные: {e}"})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._send(500, {"error": str(e)})

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")


def serve(host="127.0.0.1", port=8000, root=None):
    Handler.root = root
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"AeroCalc API {__version__}: http://{host}:{port}  (Ctrl+C — остановка)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
