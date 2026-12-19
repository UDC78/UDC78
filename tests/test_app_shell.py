"""Оболочка программы: схема форм, локальный сервер окна, задания, файлы, проекты."""
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_schema_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_schema.py"), "--check"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((ROOT / "aerocalc" / "data" / "form_schema.json").read_text(encoding="utf-8"))
    keys = {f["key"] for sec in s["sections"] for f in sec["fields"]}
    for k in ("wing.span", "propulsion.prop_diameter", "tail_booms.spacing_m", "launch.type", "gear.main_x_m"):
        assert k in keys, k
    unlabeled = [f["key"] for sec in s["sections"] for f in sec["fields"] if f["label"] == f["key"].split(".")[-1]]
    assert len(unlabeled) <= 3, unlabeled


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    from aerocalc.app_server import App, start_server
    wd = tmp_path_factory.mktemp("work")
    app = App(wd)
    srv, url = start_server(app)
    yield app, url
    srv.shutdown()


def call(url, path, body=None, host=None):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Host": host} if host else {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read()) if "json" in r.headers.get("Content-Type", "") else r.read()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_security(shell):
    app, url = shell
    base = url.split("/t/")[0]
    assert call(base + "/t/wrong/", "app/info")[0] == 404
    assert call(url, "app/info", host="evil.example")[0] == 403
    req = urllib.request.Request(url + "files/%2e%2e/%2e%2e/secret.txt")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403


def test_page_info_schema(shell):
    app, url = shell
    st, html = call(url, "")
    assert st == 200 and b"AeroCalc" in html and b"__VERSION__" not in html
    st, info = call(url, "app/info")
    kinds = {e["kind"] for e in info["examples"]}
    assert {"aircraft", "pyro"} <= kinds and info["statuses"]
    st, sch = call(url, "app/schema")
    assert len(sch["sections"]) > 15


def test_open_check_save_relocate(shell):
    app, url = shell
    src = app.examples / "fighter_stores.json"
    st, r = call(url, "app/open", {"path": str(src)})
    assert st == 200 and r["kind"] == "aircraft"
    st, chk = call(url, "app/check", {"data": r["data"], "path": r["path"]})
    assert st == 200 and not chk["errors"] and chk["derived"]
    new = app.work / "copies" / "f.json"
    st, sv = call(url, "app/save", {"path": str(new), "data": r["data"], "from": r["path"]})
    assert st == 200 and new.exists()
    files = [c["file"] for c in json.loads(new.read_text(encoding="utf-8"))["components"]]
    assert all((new.parent / f).resolve().exists() for f in files), files
    assert str(new.resolve()) in call(url, "app/info")[1]["recent"]


def test_job_and_results(shell):
    app, url = shell
    src = shutil.copy(app.examples / "light_aircraft.json", app.work / "la.json")
    st, j = call(url, "app/run", {"cmd": "wind", "path": str(src), "args": ["--no-viewer"], "title": "ветер"})
    assert st == 200
    for _ in range(600):
        st, j = call(url, f"app/job/{j['id']}")
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j["log"][-2000:]
    assert j["outputs"] and j["outputs"][0]["url"].startswith("files/results/la/wind-")
    st, page = call(url, j["outputs"][0]["url"])
    assert st == 200 and b"<html" in page[:500].lower()
    assert any(r["aircraft"] == "la" for r in call(url, "app/results")[1])
    assert call(url, "app/run", {"cmd": "serve", "path": str(src)})[0] == 400


def test_airfoils_and_use(shell):
    app, url = shell
    st, rows = call(url, "app/airfoils?q=clark&limit=5&re=200000")
    assert st == 200 and rows and "ld_max" in rows[0]
    st, af = call(url, "app/airfoil/clarky")
    assert st == 200 and len(af["x"]) == len(af["y"]) > 50
    data = json.loads((app.examples / "light_aircraft.json").read_text(encoding="utf-8"))
    st, r = call(url, "app/airfoil-use", {"data": data, "name": "clarky"})
    assert st == 200 and r["data"]["wing"]["airfoil"].lower().startswith("clark") and r["re"] > 1e5


def test_projects(shell):
    app, url = shell
    data = json.loads((app.examples / "fighter_stores.json").read_text(encoding="utf-8"))
    st, m = call(url, "app/projects", {"name": "Тест оболочки", "client": "Заказчик", "aircraft": data,
                                        "path": str(app.examples / "fighter_stores.json")})
    assert st == 200, m
    saved = json.loads((app.projects / m["id"] / "aircraft.json").read_text(encoding="utf-8"))
    assert all(c["data"] for c in saved["components"])          # модели встроены в проект
    st, lst = call(url, "app/projects")
    assert any(p["id"] == m["id"] for p in lst)
    st, r = call(url, f"app/project/{m['id']}/status", {"status": app_status(1)})
    assert st == 200 and r["status"] == app_status(1)
    st, p = call(url, f"app/project/{m['id']}")
    assert p["aircraft_path"].endswith("aircraft.json")


def app_status(i):
    from aerocalc.projects import STATUSES
    return STATUSES[i]


def test_desktop_selftest(tmp_path):
    r = subprocess.run([sys.executable, "-m", "aerocalc.desktop", "--selftest", "--workdir", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr


def test_model_upload_place_preview(shell):
    import base64
    app, url = shell
    ac_path = app.work / "up" / "plane.json"
    ac_path.parent.mkdir(exist_ok=True)
    shutil.copy(app.examples / "light_aircraft.json", ac_path)
    raw = (app.examples / "models" / "drop_tank_1000l.stl").read_bytes()
    st, r = call(url, "app/model-upload", {"name": "бак 1000 л.stl", "data": base64.b64encode(raw).decode(),
                                           "path": str(ac_path)})
    assert st == 200, r
    assert r["units"] == "mm" and r["file"].startswith("models/") and (ac_path.parent / r["file"]).exists()
    assert 4.0 < r["props"]["length_m"] < 4.6 and r["props"]["closed"]
    data = json.loads(ac_path.read_text(encoding="utf-8"))
    data["components"] = [{"name": "бак", "file": r["file"], "units": r["units"]}]
    st, pl = call(url, "app/model-place", {"data": data, "index": 0, "preset": "wing", "path": str(ac_path)})
    assert st == 200 and pl["mirror_y"] and pl["position"][1] > 1.0 and pl["position"][2] < 0
    data["components"][0].update(pl)
    st, pv = call(url, "app/preview", {"data": data, "path": str(ac_path)})
    assert st == 200 and not pv["errors"]
    assert sum(m["comp"] == 0 for m in pv["meshes"]) == 2          # модель и зеркальная копия
    st, pr = call(url, "app/model-props", {"component": data["components"][0], "path": str(ac_path)})
    assert st == 200 and 0.9 < pr["volume_m3"] < 1.1
    st, e = call(url, "app/model-upload", {"name": "x.txt", "data": "AAAA", "path": str(ac_path)})
    assert st == 400
