"""Сквозные тесты: модель, полный расчёт, отчёт, ANSYS-экспорт, проекты, REST API."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from aerocalc import projects
from aerocalc.analysis import run_analysis
from aerocalc.ansys_export import export_ansys
from aerocalc.api import Handler
from aerocalc.model import Aircraft
from aerocalc.report import build_html

EX = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def bizjet():
    return run_analysis(Aircraft.load(EX / "bizjet.json"))


@pytest.fixture(scope="module")
def light():
    return run_analysis(Aircraft.load(EX / "light_aircraft.json"))


@pytest.fixture(scope="module")
def fighter():
    return run_analysis(Aircraft.load(EX / "fighter.json"))


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="неизвестные поля"):
        Aircraft.from_dict({"wing": {"aera": 10}})


def test_invalid_values_rejected():
    with pytest.raises(ValueError):
        Aircraft.from_dict({"propulsion": {"type": "rocket"}}).validate()


def test_results_are_json(bizjet, light, fighter):
    for r in (bizjet, light, fighter):
        json.dumps(r, allow_nan=False)
        assert "economics" not in r


def test_all_modules_present(fighter):
    for key in ("propulsion", "performance", "maneuver", "design", "stall", "loads", "structures",
                "flutter", "fatigue", "stability", "dynamics"):
        assert key in fighter, key


def test_fighter_plausible(fighter):
    p, mv, dz = fighter["performance"], fighter["maneuver"], fighter["design"]
    assert 14000 < p["climb"]["ceiling_service_m"] < 19000
    assert p["climb_mil"]["ceiling_service_m"] < p["climb"]["ceiling_service_m"]
    assert fighter["loads"]["n_limit_pos"] == pytest.approx(9.0)
    d = mv["doghouse"]
    assert 14 < d["max_instantaneous_rate"]["deg_s"] < 26
    assert d["max_sustained_rate"]["deg_s"] < d["max_instantaneous_rate"]["deg_s"]
    assert 0.6 < d["corner_mach"] < 1.0
    assert mv["rutowski"]["reachable"] and 30 < mv["rutowski"]["time_s"] < 300
    assert dz["mission"]["result_kind"] == "radius" and 200 < dz["mission"]["result_km"] < 1200
    assert abs(dz["weights"]["difference_pct"]) < 25
    assert fighter["flutter"]["ok"]
    assert fighter["fatigue"]["safe_life_ok"]


def test_fighter_needs_fbw(fighter):
    dy = fighter["dynamics"]
    assert fighter["stability"]["static_margin_aft"] < 0          # статически неустойчив (RSS)
    combat = next(c for c in dy["conditions"] if c["category"] == "A")
    assert combat["levels"]["short_period"] > 1
    assert combat["sas"]["level_short_period"] == 1
    sp = combat["sas"]["closed_loop"]["short_period"]
    assert sp["re"] < 0 and sp["zeta"] == pytest.approx(0.7, abs=0.05)


def test_transport_flying_qualities(bizjet, light):
    for r in (bizjet, light):
        for c in r["dynamics"]["conditions"]:
            lv = dict(c["levels"])
            if "yaw_damper" in c:
                lv["dutch_roll"] = c["yaw_damper"]["level_dutch_roll"]
            if "sas" in c:
                lv["short_period"] = c["sas"]["level_short_period"]
            assert lv["short_period"] == 1 and lv["phugoid"] <= 2 and lv["dutch_roll"] <= 2


def test_bizjet_plausible(bizjet):
    p = bizjet["performance"]
    assert 0.015 < bizjet["aero"]["cd0_cruise"] < 0.03
    assert 11 < bizjet["aero"]["ld_max"] < 18
    assert 100 < p["v_speeds_kt"]["VS1_clean"] < 150
    assert 500 < p["cruise"]["fuel_flow_kg_h"] < 1200
    assert 11000 < p["climb"]["ceiling_service_m"] < 15500
    assert 4000 < max(x["range_km"] for x in p["payload_range"]) < 9000
    assert bizjet["loads"]["n_limit_pos"] == pytest.approx(2.1 + 24000 / (17000 / 0.45359237 + 10000), rel=1e-6)
    assert bizjet["structures"]["status"] == "ПРОЧНОСТЬ ОБЕСПЕЧЕНА"
    assert bizjet["stability"]["static_margin_aft"] > 0
    assert bizjet["design"]["mission"]["result_kind"] == "range"
    assert bizjet["flutter"]["ok"] and bizjet["structures"]["divergence_ok"]


def test_light_plausible(light):
    p = light["performance"]
    assert 45 < p["v_speeds_kt"]["VS1_clean"] < 65
    assert p["n_limit"] == pytest.approx(3.8)
    assert light["stall"]["critical_section"]["pattern"] == "корневой"
    assert 200 < p["takeoff"]["field_length_m"] < 700


def test_payload_range_monotonic(bizjet):
    pr = bizjet["performance"]["payload_range"]
    r = [x["range_km"] for x in pr]
    assert r == sorted(r)
    assert pr[0]["range_km"] == 0


def test_report_html(bizjet, fighter):
    h = build_html(bizjet)
    assert h.startswith("<!DOCTYPE html>")
    assert h.count("data:image/png;base64") >= 20
    hf = build_html(fighter)
    for title in ("Манёвренность", "флаттер", "Усталость", "Динамика полёта", "Диаграмма ограничений"):
        assert title in hf
    assert "Экономика" not in hf


def test_ansys_export(tmp_path):
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.loads import vn_diagram
    from aerocalc.performance import Performance
    from aerocalc.structures import wing_fem
    ac = Aircraft.load(EX / "bizjet.json")
    aero = Aerodynamics(ac)
    fem = wing_fem(ac, aero, vn_diagram(ac, aero, Performance(ac, aero)))
    files = export_ansys(ac, aero, fem, tmp_path)
    assert len(files) == 7
    stl = (tmp_path / "wing_halfspan.stl").read_text()
    assert stl.count("facet normal") > 1000
    mac = (tmp_path / "mechanical_wing_beam.mac").read_text()
    assert "BEAM188" in mac and "ANTYPE,MODAL" in mac
    assert mac.count("\nE,") >= 30


def test_projects_workflow(tmp_path):
    m = projects.create_project("Тестовый проект", "ООО Тест", EX / "light_aircraft.json", root=tmp_path)
    r = projects.run_project(m["id"], root=tmp_path)
    assert (Path(r["dir"]) / "report.html").exists()
    projects.set_status(m["id"], "на проверке", root=tmp_path)
    lst = projects.list_projects(root=tmp_path)
    assert lst[0]["status"] == "на проверке" and lst[0]["runs"] == 1


def test_rest_api(tmp_path, monkeypatch):
    monkeypatch.setenv("AEROCALC_API_KEY", "secret")
    Handler.root = tmp_path
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def call(path, data=None, key="secret"):
        req = urllib.request.Request(base + path, data=None if data is None else json.dumps(data).encode(),
                                     headers={"X-API-Key": key, "Content-Type": "application/json"},
                                     method="GET" if data is None else "POST")
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read()

    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            call("/health", key="wrong")
        assert e.value.code == 401
        assert call("/health")[0] == 200
        ac = json.loads((EX / "light_aircraft.json").read_text())
        st, body = call("/api/analyze", ac)
        assert st == 200 and "summary" in json.loads(body)
        st, body = call("/api/projects", {"name": "API проект", "template": "bizjet"})
        pid = json.loads(body)["id"]
        assert call(f"/api/projects/{pid}/run", {})[0] == 200
        st, body = call(f"/api/projects/{pid}/report")
        assert body.startswith(b"<!DOCTYPE html>")
    finally:
        srv.shutdown()
