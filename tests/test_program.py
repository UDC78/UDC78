"""Сквозные тесты: модель, полный расчёт, отчёт, ANSYS-экспорт, проекты, REST API."""
import base64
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
    assert len(files) == 8
    from aerocalc.mesh import load_mesh
    full = load_mesh(tmp_path / "aircraft_full.stl")
    assert len(full.faces) > 5000
    stl = (tmp_path / "wing_halfspan.stl").read_text()
    assert stl.count("facet normal") > 1000
    mac = (tmp_path / "mechanical_wing_beam.mac").read_text()
    assert "BEAM188" in mac and "ANTYPE,MODAL" in mac
    assert mac.count("\nE,") >= 30


def test_projects_workflow(tmp_path):
    m = projects.create_project("Тестовый проект", "ООО Тест", EX / "light_aircraft.json", root=tmp_path)
    r = projects.run_project(m["id"], root=tmp_path)
    assert (Path(r["dir"]) / "report.html").exists()
    assert (Path(r["dir"]) / "viewer.html").exists()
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
        st, body = call(f"/api/projects/{pid}/viewer")
        assert b"WebGL" in body
        # 3D-модели через API: только base64, пути к файлам запрещены
        tank = base64.b64encode((EX / "models" / "drop_tank_1000l.stl").read_bytes()).decode()
        st, body = call("/api/model-info?units=mm", {"data": tank, "format": "stl"})
        assert 1000 < 1000 * json.loads(body)["volume_m3"] < 1100
        bad = dict(ac, components=[{"name": "x", "file": "/etc/passwd"}])
        with pytest.raises(urllib.error.HTTPError) as e:
            call("/api/analyze", bad)
        assert e.value.code == 400
        good = dict(ac, components=[{"name": "Бак", "data": tank, "format": "stl", "units": "mm",
                                     "position": [2.0, 1.5, -0.6], "mirror_y": True}])
        st, body = call("/api/flow?alpha=4", good)
        assert st == 200 and b"WebGL" in body and "Бак".encode() in body
    finally:
        srv.shutdown()


@pytest.fixture(scope="module")
def stores():
    return run_analysis(Aircraft.load(EX / "fighter_stores.json"), ["aero", "flow"])


def test_imported_models_add_drag(stores, fighter):
    bd = stores["aero"]["cd0_breakdown"]
    assert "Подвесной бак" in bd and "Подвесной бак (лев.)" in bd and "Контейнер" in bd
    d = bd["total"] - fighter["aero"]["cd0_breakdown"]["total"]
    assert 0.001 < d < 0.006
    names = [e["name"] for e in stores["flow"]["elements"]]
    assert "Подвесной бак" in names and "Контейнер" in names


def test_flow_results(fighter, bizjet):
    for r in (fighter, bizjet):
        fl = r["flow"]
        assert 0.1 < fl["CL_lattice"] < 1.0
        kinds = {e["kind"] for e in fl["elements"]}
        assert {"wing", "htail", "vtail", "body"} <= kinds
        wing = next(e for e in fl["elements"] if e["kind"] == "wing")
        assert wing["cp_min"] < -0.3 and 0.5 < wing["cp_max"] <= 1.3
        assert len(fl["faces"]) > 3000 and "airfoil_field" in fl


def test_viewer(tmp_path):
    from aerocalc.viewer import write_viewer
    ac = Aircraft.load(EX / "fighter_stores.json")
    r = write_viewer(ac, tmp_path / "v.html", alphas=[4.0], n_lines=12)
    h = (tmp_path / "v.html").read_text(encoding="utf-8")
    assert h.startswith("<!DOCTYPE html>") and "const D = {" in h
    assert h.count("</script>") == 1                       # данные не разрывают тег script
    assert len(r["flow"]["cases"][0]["streamlines"]) >= 12
    pts = r["flow"]["cases"][0]["streamlines"][0]["points"]
    assert pts[-1][0] > 15                                 # линия тока проходит весь самолёт


def test_cli_flow_and_model_info(tmp_path, capsys):
    from aerocalc.cli import main
    assert main(["model-info", str(EX / "models" / "sensor_pod.obj")]) == 0
    assert "объём" in capsys.readouterr().out
    assert main(["flow", str(EX / "light_aircraft.json"), "-o", str(tmp_path), "--alpha", "3", "--lines", "10"]) == 0
    for f in ("viewer.html", "aircraft.stl", "aircraft.obj", "flow.json"):
        assert (tmp_path / f).exists()


def test_project_embeds_models(tmp_path):
    m = projects.create_project("Баки", "", EX / "fighter_stores.json", root=tmp_path)
    d = json.loads((tmp_path / m["id"] / "aircraft.json").read_text(encoding="utf-8"))
    assert all(c["data"] and not c["file"] for c in d["components"])
    ac = Aircraft.load(tmp_path / m["id"] / "aircraft.json")
    from aerocalc.aerodynamics import Aerodynamics
    assert len(Aerodynamics(ac).components) == 3


# ---------------------------------------------------------------- двухбалочная схема и пиростарт

@pytest.fixture(scope="module")
def uav():
    return run_analysis(Aircraft.load(EX / "uav_twin_boom.json"), quick=True)


def test_uav_twin_boom_results(uav):
    assert "tail" in uav and "launch" in uav
    b = uav["tail"]["booms"]
    assert 0.5 < b["mass_total_kg"] < 15
    assert b["htail_rotation_deg"] <= 1.5 + 1e-6          # стенка подобрана по жёсткости
    assert b["f_bending_hz"] > 5
    assert "tail_booms" in uav["aero"]["cd0_breakdown"]
    assert "tail_booms" in uav["design"]["weights"]["components_kg"]
    json.dumps(uav)
    html_ = build_html(uav)
    assert "Хвостовые балки" in html_ and "Пиротехнический старт" in html_


def test_twin_boom_meshes():
    from aerocalc.mesh import aircraft_meshes
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    ms = aircraft_meshes(ac)
    kinds = [m.kind for m in ms]
    assert kinds.count("boom") == 2 and kinds.count("vtail") == 2 and kinds.count("htail") == 1
    ht = next(m for m in ms if m.kind == "htail")
    span = ht.vertices[:, 1].max() - ht.vertices[:, 1].min()
    assert span == pytest.approx(ac.tail_booms.spacing_m, rel=0.02)
    booms = [m for m in ms if m.kind == "boom"]
    ys = sorted(float(m.vertices[:, 1].mean()) for m in booms)
    assert ys[1] - ys[0] == pytest.approx(ac.tail_booms.spacing_m, rel=0.02)


def test_tail_arm_study_monotonic(uav):
    rows = uav["tail"]["study"]["rows"]
    sm = [r["static_margin_aft"] for r in rows]
    mass = [r["boom_mass_kg"] for r in rows]
    assert all(b > a for a, b in zip(sm, sm[1:]))
    assert all(b > a for a, b in zip(mass, mass[1:]))


def test_longer_arm_moves_tail_aft():
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.tail_arm import layout
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    aero = Aerodynamics(ac)
    l1 = layout(ac, aero.pf)
    ac.htail.arm += 0.5
    ac.vtail.arm += 0.5
    l2 = layout(ac, aero.pf)
    assert l2["x_htail_le"] - l1["x_htail_le"] == pytest.approx(0.5)
    assert l2["boom_length"] - l1["boom_length"] == pytest.approx(0.5, abs=0.01)


def test_launch_physics():
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.launch import LaunchSim, booster_thrust, propellant_mass
    from aerocalc.performance import Performance
    from aerocalc.units import G0
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    lc = ac.launch
    # профиль тяги: средняя тяга равна заданной
    import numpy as np
    for prof in ("flat", "progressive", "regressive"):
        lc.thrust_profile = prof
        t = np.linspace(0, lc.booster_burn_s, 2001)
        avg = np.trapezoid([booster_thrust(lc, x) for x in t], t) / lc.booster_burn_s
        assert avg == pytest.approx(lc.booster_thrust_N * lc.booster_count, rel=1e-3)
    assert propellant_mass(lc) == pytest.approx(lc.booster_thrust_N * lc.booster_burn_s / (lc.isp_s * G0))
    lc.thrust_profile = "flat"
    aero = Aerodynamics(ac)
    perf = Performance(ac, aero)
    r = LaunchSim(ac, aero, perf).run()
    h = r["history"]
    # на направляющей скорость растёт, nx ≈ (T·cos φуск + Tдв)/(m g) − трение
    m0 = r["launch_mass_kg"]
    tb = lc.booster_thrust_N * np.cos(np.radians(lc.booster_angle_deg))
    assert r["n_x_max"] == pytest.approx((tb + perf.thrust(0, 0)) / (m0 * G0), rel=0.15)
    burn = [v for t_, v in zip(h["t"], h["V"]) if t_ <= lc.booster_burn_s]
    assert all(b >= a - 1e-9 for a, b in zip(burn, burn[1:]))
    assert r["ok"] and not r["crashed"]
    assert r["burnout"]["V_kt"] > r["V_safe_kt"]
    # без ускорителя старт невозможен
    lc.booster_thrust_N = 1.0
    assert not LaunchSim(ac, aero, perf).run()["ok"]


def test_launch_required_thrust_and_offset(uav):
    lc = uav["launch"]
    req = lc["required"]
    assert req["found"]
    m = lc["nominal"]["launch_mass_kg"] * 9.80665
    assert 0.5 * m < req["thrust_N"] < lc["params"]["booster_thrust_N"] * lc["params"]["booster_count"]
    rows = lc["sensitivity"]["rows"]
    mid = next(r for r in rows if abs(r["offset_m"]) < 1e-9)
    edge = max(rows, key=lambda r: r["offset_m"])
    # смещение линии тяги увеличивает отклонение по тангажу
    assert edge["theta_dev_ap_deg"] > mid["theta_dev_ap_deg"]
    # длинная направляющая — выше скорость схода
    v = [x["V_exit_kt"] for x in lc["rail_study"]]
    assert all(b >= a for a, b in zip(v, v[1:]))


def test_ground_rato_shortens_roll():
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.launch import ground_rato
    from aerocalc.performance import Performance
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    aero = Aerodynamics(ac)
    g = ground_rato(ac, aero, Performance(ac, aero))
    assert g["ground_roll_rato_m"] < g["ground_roll_normal_m"]


def test_cli_edit(tmp_path, capsys):
    from aerocalc.cli import main
    out = tmp_path / "e.json"
    assert main(["edit", str(EX / "uav_twin_boom.json"), "htail.arm=2.8", "tail_booms.spacing_m=1.9",
                 "launch.autopilot=false", "-o", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["htail"]["arm"] == 2.8 and d["tail_booms"]["spacing_m"] == 1.9 and d["launch"]["autopilot"] is False
    assert "V_ГО" in capsys.readouterr().out
    assert main(["edit", str(out), "htail.armm=3"]) == 2           # неизвестное поле
    assert main(["edit", str(out), "htail.arm=abc"]) == 2          # не число
    assert main(["edit", str(out), "tail_booms.spacing_m=50"]) == 2  # шире размаха
    assert json.loads(out.read_text(encoding="utf-8"))["htail"]["arm"] == 2.8   # файл не испорчен


def test_viewer_design_editor(tmp_path):
    from aerocalc.viewer import write_viewer
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    p = tmp_path / "v.html"
    write_viewer(ac, p, n_lines=10)
    t = p.read_text(encoding="utf-8")
    assert '"design"' in t and "Скачать JSON" in t and '"twin":true' in t


# ---------------------------------------------------------------- ДВС, винт, шасси, сводная ведомость

def test_piston_propeller_model():
    import math
    from aerocalc.atmosphere import isa
    from aerocalc.propulsion import Engine, blade_losses
    ac = Aircraft.load(EX / "light_aircraft.json")
    p = ac.propulsion
    e = Engine(ac)
    A = math.pi * p.prop_diameter ** 2 / 4
    k_m, P_pr = blade_losses(0.0, 1.225, p.prop_diameter, p.prop_rpm, p.prop_blades, isa(0).a)
    Om, R = p.prop_rpm * math.pi / 30, p.prop_diameter / 2
    assert k_m == 1.0 and P_pr == pytest.approx(               # профильная мощность лопастей на месте
        p.prop_blades * 0.5 * 1.225 * p.prop_cd0 * p.prop_chord_ratio * p.prop_diameter * Om ** 3
        * (R ** 4 - (0.2 * R) ** 4) / 4)
    T0 = (p.figure_of_merit * p.power_kW * 1e3 - P_pr) ** (2 / 3) * (2 * 1.225 * A) ** (1 / 3)
    assert e.thrust(0, 0) == pytest.approx(T0, rel=2e-3)
    sig = isa(3000).rho / 1.225
    assert e.shaft_power(3000) == pytest.approx(p.power_kW * 1e3 * (1.132 * sig - 0.132), rel=1e-3)
    p.supercharged, p.critical_altitude_m = True, 4000
    assert e.shaft_power(3000) == pytest.approx(p.power_kW * 1e3)
    p.supercharged, p.engine_kind = False, "turboprop"
    assert e.shaft_power(3000) == pytest.approx(p.power_kW * 1e3 * sig ** 0.7, rel=1e-3)
    # частичный режим согласован с полным; на малой тяге КПД падает (профильные потери при тех же оборотах)
    V = 60.0
    Tf = e.thrust(V, 0)
    assert e.prop_eta(V, 0, Tf) == pytest.approx(e.prop_eta(V, 0), rel=1e-3)
    assert e.prop_eta(V, 0, 0.3 * Tf) < e.prop_eta(V, 0, 0.9 * Tf) < p.prop_efficiency


def test_power_effects_tractor_vs_pusher():
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.stability import static_stability
    ac = Aircraft.load(EX / "light_aircraft.json")
    tr = static_stability(ac, Aerodynamics(ac))["power"]
    assert tr["dh_prop"] < 0 and tr["dCn_beta_prop"] < 0          # тянущий винт дестабилизирует
    ac.propulsion.placement = "pusher"
    pu = static_stability(ac, Aerodynamics(ac))["power"]
    assert pu["dh_prop"] > 0 and pu["dCn_beta_prop"] > 0 and pu["slipstream_coverage"] == 0
    ac.propulsion.placement, ac.propulsion.thrust_line_z_m = "tractor", -0.3
    lo = static_stability(ac, Aerodynamics(ac))["power"]
    assert lo["Cm_thrust"] > 0 and lo["dh_thrust_line"] < 0       # линия тяги ниже ЦМ — кабрирует, дестабилизирует


def test_ground_geometry():
    import math
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.ground import ground_analysis
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    g = ground_analysis(ac, Aerodynamics(ac))
    assert g["ok"]
    pr = g["prop"]
    assert pr["strike_attitude_deg"] == pytest.approx(
        math.degrees(math.atan2(pr["static_clearance_m"], pr["x_m"] - g["main_gear_x_m"])))
    ac.gear.axis_height_m = 0.35                                 # низкое шасси: толкающий винт касается земли
    assert not ground_analysis(ac, Aerodynamics(ac))["ok"]
    ac.gear.type = "none"
    assert ground_analysis(ac, Aerodynamics(ac))["type"] == "none"
    fi = Aircraft.load(EX / "fighter.json")
    gf = ground_analysis(fi, Aerodynamics(fi))
    assert gf["ok"] and 1.0 < gf["vlof_factor_tail_limited"] <= 1.3


def test_full_analysis_datasheet_and_pyro(uav, tmp_path):
    assert uav["pyro"]["status"] in ("ok", "unconfirmed")
    assert uav["pyro"]["engine"]["placement"] == "pusher"
    assert uav["pyro"]["checks"]["propeller"]["ok"]
    groups = {x["group"] for x in uav["datasheet"]}
    for gname in ("Геометрия", "Массы", "Аэродинамика", "Силовая установка", "Скорости", "ЛТХ", "Взлёт и посадка",
                  "Нагрузки", "Прочность", "Аэроупругость", "Ресурс", "Устойчивость", "Пиростарт"):
        assert gname in groups
    html = build_html(uav)
    for key in ("Сводная ведомость", "Воздушный винт", "Влияние работающего винта", "Шасси: геометрия",
                "Пиротехнический старт: полный расчёт"):
        assert key in html
    from aerocalc.report import write_csv_tables
    files = write_csv_tables(uav, tmp_path)
    assert any(f.endswith("datasheet.csv") for f in files)


# ---------------------------------------------------------------- подбор диаметра винта

def test_prop_sizing_optimum_and_limits(tmp_path):
    from aerocalc.cli import main
    from aerocalc.propsize import prop_sweep
    ac = Aircraft.load(EX / "light_aircraft.json")
    r = prop_sweep(ac, n=15)
    D = [x["diameter_m"] for x in r["rows"]]
    roc = [x["roc_ms"] for x in r["rows"]]
    i = roc.index(max(roc))
    assert 0 < i < len(D) - 1                                     # внутренний оптимум (профильные и волновые потери)
    assert r["recommended_m"] == r["optima"]["climb"]["diameter_m"]
    lo, hi = r["feasible_range_m"]
    big = [x for x in r["rows"] if x["diameter_m"] > hi]
    assert big and all(not x["ok"] for x in big)
    assert any("Mконца" in s for x in big for s in x["limits"])   # большой винт упирается в Mконца и зазор
    assert any("Зазор винта до земли" in s for x in big for s in x["limits"])
    # другие обороты (редуктор): меньше Mконца — допустим больший диаметр
    r2 = prop_sweep(ac, n=15, rpm=2200)
    assert r2["feasible_range_m"][1] >= hi
    # пиростарт: зазор винта до струи ускорителя входит в ограничения
    u = Aircraft.load(EX / "uav_twin_boom.json")
    ru = prop_sweep(u, n=9, goal="static")
    assert any(x.get("plume_clearance_m") is not None for x in ru["rows"])
    assert ru["recommended_m"] == max(x["diameter_m"] for x in ru["rows"] if x["ok"])
    # командная строка: --apply записывает рекомендуемый диаметр
    out = tmp_path / "light_d.json"
    assert main(["prop-size", str(EX / "light_aircraft.json"), "--goal", "cruise", "--apply", "-o", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["propulsion"]["prop_diameter"] == pytest.approx(prop_sweep(ac, goal="cruise")["recommended_m"], abs=1e-3)


def test_prop_sizing_in_report_and_viewer():
    from aerocalc.viewer import design_payload, prop_mesh
    from aerocalc.aerodynamics import Aerodynamics
    ac = Aircraft.load(EX / "light_aircraft.json")
    res = run_analysis(ac, ["aero", "propulsion", "propsize"])
    assert res["prop_sizing"]["current"]["diameter_m"] == pytest.approx(1.9)
    html = build_html(res)
    assert "Подбор диаметра воздушного винта" in html
    assert any("Диаметр винта" in x["parameter"] for x in res["datasheet"])
    V, F, hub = prop_mesh(ac)
    assert hub[0] == 0.0 and abs(V[:, 1:]).max() <= 1.9 / 2 + 1e-9   # тянущий винт в носу, радиус D/2
    dp = design_payload(ac, Aerodynamics(ac))
    assert dp["prop"]["D"] == pytest.approx(1.9) and len(dp["prop"]["rows"]) >= 20
