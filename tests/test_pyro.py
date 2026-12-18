"""Программа расчёта пиротехнического старта: двигатель, движение, статистика, отчёт, CLI, API."""
import json
import math
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from aerocalc.pyro import PyroConfig, Simulator, motor_curve, run_pyro
from aerocalc.pyro.config import Motor
from aerocalc.pyro.motor import _mach_from_area, thrust_coefficient
from aerocalc.pyro.report import build_pyro_html
from aerocalc.units import G0

EX = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def target():
    cfg = PyroConfig.load(EX / "pyro_target.json")
    return run_pyro(cfg, quick=True)


# ---------------------------------------------------------------- сопло и внутренняя баллистика

def test_nozzle_isentropic():
    # ε = 1.6875 ↔ M = 2 при γ = 1.4 (таблицы изоэнтропического течения)
    assert _mach_from_area(1.6875, 1.4) == pytest.approx(2.0, rel=1e-3)
    # CF в пустоте для γ = 1.2, ε = 10 ≈ 1.75 (Sutton)
    cf, pe = thrust_coefficient(7e6, 0.0, 10.0, 1.2)
    assert cf == pytest.approx(1.75, abs=0.03)
    # оптимальное расширение: pe = pa → CF максимален
    from aerocalc.pyro.motor import optimal_expansion
    eps = optimal_expansion(7e6, 101325, 1.2)
    cf_opt = thrust_coefficient(7e6, 101325, eps, 1.2)[0]
    assert cf_opt > thrust_coefficient(7e6, 101325, eps * 0.7, 1.2)[0]
    assert cf_opt > thrust_coefficient(7e6, 101325, eps * 1.4, 1.2)[0]


def test_grain_ballistics():
    m = Motor(mode="grain")
    c = motor_curve(m, 15.0)
    pr, g = m.propellant, m.grain
    vol = g.segments * math.pi / 4 * (g.outer_diameter_m**2 - g.inner_diameter_m**2) * g.segment_length_m
    assert c["propellant_kg"] == pytest.approx(pr.density * vol)
    # равновесное давление по Kn: p = (ρ·a·Kn·c*)^(1/(1−n))
    def p_eq(kn):
        return (pr.density * pr.burn_a * math.exp(pr.temp_sensitivity * (15 - pr.T_ref_C)) * kn * pr.c_star) \
            ** (1 / (1 - pr.burn_n))
    p, t = np.asarray(c["p"]), np.asarray(c["t"])
    # нестационарная камера: старт с давления воспламенителя, выход на равновесие за несколько τ
    assert p[0] == pytest.approx(m.igniter_pressure_MPa * 1e6, rel=0.05)
    assert 0 < c["ignition_rise_s"] < 0.1 and c["tail_off_s"] > 0
    i = int(np.searchsorted(t, c["ignition_rise_s"] + 10 * c["chamber_time_constant_ms"] / 1000))
    assert p_eq(c["Kn_range"][0]) * 0.97 < p[i] < p_eq(c["Kn_range"][1]) * 1.03
    assert c["pc_max_MPa"] * 1e6 < p_eq(c["Kn_range"][1]) * 1.03
    assert c["port_throat_ratio"] > 2
    assert 200 < c["isp_s"] < 260
    # горячий заряд — выше давление и тяга, короче работа; импульс почти тот же
    hot, cold = motor_curve(m, 50.0), motor_curve(m, -40.0)
    assert hot["pc_max_MPa"] > c["pc_max_MPa"] > cold["pc_max_MPa"]
    assert hot["burn_time_s"] < c["burn_time_s"] < cold["burn_time_s"]
    assert hot["impulse_Ns"] == pytest.approx(cold["impulse_Ns"], rel=0.05)


def test_simple_and_table_impulse_preserved():
    m = Motor(mode="simple", thrust_N=3000, burn_s=1.0, profile="regressive", ignition_delay_s=0)
    for T in (-40, 15, 50):
        c = motor_curve(m, T)
        assert c["impulse_Ns"] == pytest.approx(3000 * 1.0, rel=0.03)
    t = Motor(mode="table", table=[[0, 0], [0.05, 1000], [0.9, 900], [1.0, 0]], ignition_delay_s=0)
    c = motor_curve(t, t.propellant.T_ref_C)
    assert c["impulse_Ns"] == pytest.approx(np.trapezoid([0, 1000, 900, 0], [0, 0.05, 0.9, 1.0]), rel=0.03)
    assert c["propellant_kg"] == pytest.approx(c["impulse_Ns"] / (t.isp_s * G0), rel=0.03)


# ---------------------------------------------------------------- движение

def test_rail_phase_physics():
    cfg = PyroConfig.load(EX / "pyro_target.json")
    cfg.aircraft.engine_on = False
    cfg.launcher.friction = 0.0
    cfg.motor.angle_deg = 0.0
    curve = motor_curve(cfg.motor, cfg.motor.propellant.T_ref_C)
    r = Simulator(cfg, curve).run()
    h = r["history"]
    # на направляющей без трения: a = T/m − g·sinγ (аэродинамика мала на малой скорости)
    i = next(k for k, t in enumerate(h["t"]) if t > 0.06)
    m = h["mass"][i]
    a_exp = h["Tb"][i] / m - G0 * math.sin(math.radians(cfg.launcher.angle_deg))
    assert h["nx"][i] == pytest.approx(a_exp / G0 + math.sin(math.radians(cfg.launcher.angle_deg)), rel=0.08)
    # скорость схода из энергетики по пути
    assert r["exit"]["V_kt"] > 0 and r["exit"]["t_s"] > 0
    assert r["burnout"]["V_kt"] > r["exit"]["V_kt"]


def test_tipoff_from_inclined_thrust():
    cfg = PyroConfig.load(EX / "pyro_target.json")
    curve = motor_curve(cfg.motor, 15)
    base = Simulator(cfg, curve).run()["exit"]["pitch_rate_deg_s"]
    cfg.launcher.shoe_rear_m = -0.4             # задняя опора дальше от ЦМ — больше клевок вверх
    far = Simulator(cfg, curve).run()["exit"]["pitch_rate_deg_s"]
    assert far > base
    cfg.launcher.shoe_rear_m = -0.08
    cfg.motor.angle_deg = 0.0
    assert abs(Simulator(cfg, curve).run()["exit"]["pitch_rate_deg_s"]) < abs(base)


def test_weak_booster_fails_and_ground_contact():
    cfg = PyroConfig.load(EX / "pyro_target.json")
    curve = motor_curve(cfg.motor, 15)
    r = Simulator(cfg, curve, thrust_scale=0.15).run()
    assert not r["ok"]
    assert any(not c["ok"] for c in r["checks"])


def test_headwind_raises_airspeed():
    cfg = PyroConfig.load(EX / "pyro_target.json")
    curve = motor_curve(cfg.motor, 15)
    r0 = Simulator(cfg, curve).run()
    r1 = Simulator(cfg, curve, overrides={"headwind_ms": 8.0}).run()
    assert r1["burnout"]["V_over_VS"] > r0["burnout"]["V_over_VS"]


# ---------------------------------------------------------------- комплекс

def test_pyro_analysis(target):
    json.dumps(target, allow_nan=False)
    assert target["status"] == "unconfirmed"          # 40 испытаний мало для подтверждения P ≥ 0.99
    assert all(c["ok"] is not False for c in target["conclusion"])
    assert [x["T_C"] for x in target["temperatures"]] == [-50, 15, 50]
    rq = target["required"]
    assert rq["found"] and 0 < rq["scale"] < 1 and rq["max_scale_hot"] > 1
    mc = target["monte_carlo"]
    assert mc["runs"] == 40 and mc["probability_low95"] <= mc["probability"]
    assert target["safety_zone"]["case_impact_max_m"] > 0
    v = [x["V_exit_kt"] for x in target["launcher_study"]["rail"]]
    assert all(b >= a for a, b in zip(v, v[1:]))
    html = build_pyro_html(target)
    for key in ("Пороховой ускоритель", "Номинальный старт", "Нагрузки", "Подбор ускорителя",
                "Монте-Карло", "Зона безопасности", "Боковое движение", "Отказные", "Условия площадки",
                "Струя ускорителя", "Прочность корпуса", "Прочность направляющей"):
        assert key in html
    # новые расчёты
    cw = target["crosswind"]
    assert cw["allowed_ms"] >= cw["design_ms"] and cw["ok"]
    betas = [x["sideslip_max_deg"] for x in cw["cases"]]
    assert betas[0] == 0 and all(b >= a - 1e-9 for a, b in zip(betas, betas[1:]))
    fails = {x["case"]: x for x in target["failures"]}
    one = fails["Отказ одного ускорителя"]
    assert not one["ok"] and one["heading_max_deg"] > 30       # несимметричная тяга разворачивает самолёт
    rho = [x["rho"] for x in target["sites"]]
    assert rho[0] > rho[1] > rho[2] > rho[3]                     # холод → жара → высокогорье
    ck = target["checks"]
    assert ck["case_strength"]["ok"] and ck["plume"]["ok"] and ck["separation"]["ok"] and ck["rail"]["ok"]


def test_config_from_aircraft_and_validation(tmp_path):
    from aerocalc.cli import main
    out = tmp_path / "p.json"
    assert main(["pyro-init", str(EX / "uav_twin_boom.json"), "-o", str(out), "--grain"]) == 0
    cfg = PyroConfig.load(out)
    assert cfg.aircraft.mass_kg == 180 and cfg.aircraft.Cm_alpha < 0 and cfg.motor.mode == "grain"
    d = json.loads(out.read_text(encoding="utf-8"))
    d["motor"]["mode"] = "rocket"
    with pytest.raises(ValueError):
        PyroConfig.from_dict(d).validate()
    d["motor"]["mode"] = "table"
    d["motor"]["table"] = [[0, 1], [0, 2]]
    with pytest.raises(ValueError):
        PyroConfig.from_dict(d).validate()
    with pytest.raises(ValueError):
        PyroConfig.from_dict({"motor": {"thrustN": 1}})


def test_cli_pyro(tmp_path, capsys):
    from aerocalc.cli import main
    assert main(["pyro-motor", str(EX / "pyro_uav.json"), "--temp", "-40", "50"]) == 0
    assert "p макс" in capsys.readouterr().out
    assert main(["pyro", str(EX / "pyro_target.json"), "-o", str(tmp_path), "--quick", "--runs", "20"]) == 0
    assert (tmp_path / "pyro_report.html").exists() and (tmp_path / "csv" / "monte_carlo.csv").exists()
    assert "НЕ ПОДТВЕРЖДЁН СТАТИСТИКОЙ" in capsys.readouterr().out


def test_api_pyro(tmp_path):
    from aerocalc.api import Handler
    Handler.root = tmp_path
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        body = json.loads((EX / "pyro_target.json").read_text(encoding="utf-8"))
        body["dispersion"]["runs"] = 10
        req = urllib.request.Request(base + "/api/pyro?quick=1", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            res = json.loads(r.read())
        assert res["status"] == "unconfirmed" and res["monte_carlo"]["runs"] == 10
        bad = dict(body, aircraft_file="/etc/passwd")
        req = urllib.request.Request(base + "/api/pyro", data=json.dumps(bad).encode(), method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- боковое движение и проверки

def _tgt():
    return PyroConfig.load(EX / "pyro_target.json")


def test_lateral_symmetry_and_crosswind():
    cfg = _tgt()
    c = motor_curve(cfg.motor, 15, cfg.environment.altitude_m)
    sym = Simulator(cfg, c).run(history=False)["lateral"]
    assert sym["bank_max_deg"] == 0 and sym["y_end_m"] == 0
    r = Simulator(cfg, c, overrides={"crosswind_ms": 8}).run(history=False)
    lat = r["lateral"]
    assert r["exit"]["beta_deg"] < -10                        # ветер слева направо: β < 0 на сходе
    assert lat["heading_max_deg"] > 2 and lat["bank_max_deg"] > 0.5
    assert r["shoe_load_max_N"]["lateral"] > 0


def test_booster_asymmetry_yaw():
    cfg = _tgt()
    c = motor_curve(cfg.motor, 15, cfg.environment.altitude_m)
    r = Simulator(cfg, c, overrides={"imbalance": 0.1}).run()
    # левый (y > 0 — правый борт) сильнее → нос влево, ψ < 0
    assert min(r["history"]["psi"]) < -1 and max(r["history"]["psi"]) < 0.5
    rd = Simulator(cfg, c, overrides={"delays": [0.0, 0.1]}).run(history=False)
    assert rd["lateral"]["heading_max_deg"] > 1


def test_air_density_and_case_strength():
    from aerocalc.pyro.checks import case_strength, jet_zone, rail_strength
    from aerocalc.pyro.sim import air_density
    cfg = _tgt()
    cfg.environment.altitude_m = 0
    cfg.environment.air_temperature_C = 45.0
    assert air_density(cfg.environment) == pytest.approx(101325 / (287.05 * 318.15), rel=1e-3)
    m = cfg.motor
    m.case_outer_diameter_m, m.case_wall_m, m.case_sigma_b_MPa = 0.1, 0.002, 400
    cs = case_strength(cfg, {}, 3.0)
    assert cs["p_burst_MPa"] == pytest.approx(2 * 0.002 * 400 / 0.096)
    assert cs["safety_factor"] == pytest.approx(cs["p_burst_MPa"] / m.case_mass_max_pressure_MPa)
    # стенка потребной толщины даёт ровно требуемый коэффициент
    m.case_wall_m = cs["wall_required_m"]
    assert case_strength(cfg, {}, 3.0)["safety_factor"] == pytest.approx(m.case_safety_factor, rel=1e-6)
    jz = jet_zone(cfg, {"F_max_N": 2000.0})
    assert jz["length_m"] == pytest.approx(7 * math.sqrt(2000 / air_density(cfg.environment)) / 20 * math.sqrt(2))
    rl = rail_strength(cfg, {"shoe_load_max_N": {"front": 300.0, "rear": 400.0, "lateral": 0.0}})
    L = cfg.launcher.rail_overhang_m
    assert rl["deflection_mm"] == pytest.approx(1000 * 400 * L**3 / (3 * cfg.launcher.rail_EI_Nm2))


def test_plume_hits_low_tail():
    from aerocalc.pyro.checks import plume
    cfg = _tgt()
    c = motor_curve(cfg.motor, 15)
    assert plume(cfg, c)["ok"]
    # оперение на продолжении оси струи
    m, a = cfg.motor, cfg.aircraft
    ang = math.radians(m.angle_deg)
    a.tail_z_m = m.z_from_cg_m + (a.tail_x_m - m.x_from_cg_m) * math.tan(ang)
    assert not plume(cfg, c)["ok"]


# ---------------------------------------------------------------- ДВС и толкающий винт

def _uav():
    return PyroConfig.load(EX / "pyro_uav.json")


def test_piston_engine_model():
    from aerocalc.pyro.engine import EngineModel
    cfg = _uav()
    e = cfg.engine
    m = EngineModel(cfg, 1.225, 0.0)
    A = math.pi * e.prop_diameter_m ** 2 / 4
    # статическая тяга: T = (FM·P − Pпроф)^(2/3)·(2ρA)^(1/3), Pпроф — профильная мощность лопастей
    from aerocalc.propulsion import blade_losses
    _, P_pr = blade_losses(0.0, 1.225, e.prop_diameter_m, e.rpm, e.prop_blades, 340.29,
                           e.prop_chord_ratio, e.prop_cd0)
    assert 0 < P_pr < 0.05 * e.power_kW * 1e3
    assert m.T_static == pytest.approx((e.figure_of_merit * e.power_kW * 1e3 - P_pr) ** (2 / 3)
                                       * (2 * 1.225 * A) ** (1 / 3), rel=1e-3)
    assert m.thrust(40) < m.thrust(20) < m.T_static
    assert m.thrust(60) * 60 < e.prop_efficiency * e.power_kW * 1e3       # КПД не выше заданного
    # высота: Гагг–Феррар; наддув сохраняет мощность до высоты границы
    hi = EngineModel(cfg, 0.909, 3000.0)
    assert hi.P == pytest.approx(1e3 * e.power_kW * (1.132 * 0.909 / 1.225 - 0.132))
    e.supercharged = True
    assert EngineModel(cfg, 0.909, 3000.0).P == pytest.approx(1e3 * e.power_kW)
    # реактивный момент: правое вращение — крен влево
    assert m.roll_moment() == pytest.approx(-e.power_kW * 1e3 / (e.rpm * 2 * math.pi / 60))
    # ось винта над ЦМ — пикирующий момент; толкающий винт рули не обдувает
    assert m.pitch_moment(100.0) < 0 and m.slipstream_dq(500.0) == 0
    e.placement, e.x_m = "tractor", 1.0
    assert EngineModel(cfg, 1.225, 0.0).slipstream_dq(500.0) == pytest.approx(0.6 * 500 / A)


def test_prop_torque_rolls_aircraft():
    cfg = _uav()
    c = motor_curve(cfg.motor, 15)
    r = Simulator(cfg, c).run()
    assert min(r["history"]["phi"]) < -0.2                 # без ветра крен только от реактивного момента
    cfg.engine.rotation = "left"
    r2 = Simulator(cfg, c).run()
    assert max(r2["history"]["phi"]) == pytest.approx(-min(r["history"]["phi"]), rel=0.05)


def test_pusher_prop_clearances():
    from aerocalc.pyro.checks import plume, propeller
    cfg = _uav()
    c = motor_curve(cfg.motor, 15)
    hist = Simulator(cfg, c).run()["history"]
    pp = propeller(cfg, [{"label": "n", "history": hist}])
    assert pp["ok"] and pp["rail_clearance_m"] <= pp["static_rail_clearance_m"] + 1e-9
    pl = plume(cfg, c)
    assert pl["prop"]["ok"]
    # большой винт задевает направляющую
    cfg.engine.prop_diameter_m = 1.4
    assert not propeller(cfg, [{"label": "n", "history": hist}])["ok"]
    # ускоритель под фюзеляжем с малым наклоном: струя проходит через диск толкающего винта
    cfg = _uav()
    cfg.motor.angle_deg, cfg.motor.x_from_cg_m, cfg.motor.z_from_cg_m = 12.0, -0.3, -0.064
    assert not plume(cfg, c)["prop"]["ok"]


def test_engine_validation_and_init():
    from aerocalc.pyro.config import config_from_aircraft
    cfg = config_from_aircraft(EX / "uav_twin_boom.json")
    assert cfg.engine.type == "piston" and cfg.engine.placement == "pusher" and cfg.validate() == []
    d = cfg.to_dict()
    d["engine"]["placement"] = "rear"
    with pytest.raises(ValueError):
        PyroConfig.from_dict(d).validate()
    d["engine"]["placement"] = "pusher"
    d["motor"]["offset_m"] = 0.05
    assert any("Линия тяги" in w for w in PyroConfig.from_dict(d).validate())
