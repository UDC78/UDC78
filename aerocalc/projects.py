"""Управление проектами для инженерной компании: заказчики, ревизии, история расчётов."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path

from .analysis import run_analysis
from .model import Aircraft
from .report import write_csv_tables, write_report

STATUSES = ("новый", "в работе", "на проверке", "сдан заказчику", "архив")


def workspace(root: str | Path | None = None) -> Path:
    p = Path(root or os.environ.get("AEROCALC_HOME", "projects"))
    p.mkdir(parents=True, exist_ok=True)
    return p


_TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
               ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p",
                "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def _slug(name: str) -> str:
    """ASCII-идентификатор проекта (безопасен для URL и файловых систем)."""
    s = "".join(_TR.get(ch, ch) for ch in name.strip().lower())
    s = re.sub(r"[^a-z0-9-]+", "-", s).strip("-")
    return s or "project"


def _now():
    return dt.datetime.now().isoformat(timespec="seconds")


def _embed_models(ac):
    """Встраивает 3D-модели (components.file) в JSON проекта как base64, чтобы проект был автономным."""
    import base64
    base = Path(getattr(ac, "_base_dir", "."))
    for c in ac.components:
        if c.file and not c.data:
            p = Path(c.file) if Path(c.file).is_absolute() else base / c.file
            c.data = base64.b64encode(p.read_bytes()).decode()
            c.format = c.format or p.suffix.lower().lstrip(".")
            c.file = ""


def create_project(name: str, client: str = "", template: str | Path | None = None,
                   aircraft: dict | None = None, root=None, base_dir=None) -> dict:
    ws = workspace(root)
    pid = _slug(name)
    base, k = pid, 2
    while (ws / pid).exists():
        pid = f"{base}-{k}"
        k += 1
    d = ws / pid
    d.mkdir()
    if aircraft is not None:
        ac = Aircraft.from_dict(aircraft, base_dir)
        if base_dir is not None:
            _embed_models(ac)
    elif template:
        ac = Aircraft.load(template)
        _embed_models(ac)
    else:
        ac = Aircraft(name=name)
    ac.meta.project = name
    if client:
        ac.meta.client = client
    ac.save(d / "aircraft.json")
    meta = {"id": pid, "name": name, "client": client, "status": STATUSES[0], "created": _now(),
            "updated": _now(), "runs": [], "log": [{"time": _now(), "event": "проект создан"}]}
    (d / "project.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_project(pid: str, root=None) -> dict:
    if not re.fullmatch(r"[a-z0-9-]+", pid or ""):
        raise FileNotFoundError(f"Проект '{pid}' не найден")
    p = workspace(root) / pid / "project.json"
    if not p.exists():
        raise FileNotFoundError(f"Проект '{pid}' не найден")
    return json.loads(p.read_text(encoding="utf-8"))


def _save(meta: dict, root=None):
    meta["updated"] = _now()
    (workspace(root) / meta["id"] / "project.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def list_projects(root=None) -> list[dict]:
    ws = workspace(root)
    out = []
    for d in sorted(ws.iterdir()):
        if (d / "project.json").exists():
            m = json.loads((d / "project.json").read_text(encoding="utf-8"))
            out.append({k: m[k] for k in ("id", "name", "client", "status", "updated")}
                       | {"runs": len(m["runs"])})
    return out


def set_status(pid: str, status: str, root=None) -> dict:
    if status not in STATUSES:
        raise ValueError(f"Статус должен быть одним из: {', '.join(STATUSES)}")
    m = load_project(pid, root)
    m["status"] = status
    m["log"].append({"time": _now(), "event": f"статус: {status}"})
    _save(m, root)
    return m


def run_project(pid: str, root=None) -> dict:
    ws = workspace(root)
    m = load_project(pid, root)
    ac = Aircraft.load(ws / pid / "aircraft.json")
    res = run_analysis(ac)
    rid = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rd = ws / pid / "runs" / rid
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "results.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    shutil.copy(ws / pid / "aircraft.json", rd / "aircraft.json")
    write_report(res, rd / "report.html")
    write_csv_tables(res, rd / "csv")
    from .viewer import write_viewer
    write_viewer(ac, rd / "viewer.html", n_lines=50)
    m["runs"].append({"id": rid, "time": _now(), "revision": ac.meta.revision,
                      "summary": res["summary"]})
    if m["status"] == STATUSES[0]:
        m["status"] = STATUSES[1]
    m["log"].append({"time": _now(), "event": f"расчёт {rid}"})
    _save(m, root)
    return {"project": pid, "run": rid, "dir": str(rd), "summary": res["summary"]}


def latest_run_dir(pid: str, root=None) -> Path | None:
    m = load_project(pid, root)
    if not m["runs"]:
        return None
    return workspace(root) / pid / "runs" / m["runs"][-1]["id"]
