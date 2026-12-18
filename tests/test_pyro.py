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
    kn = c["Kn_range"][0]
    p_kn = (pr.density * pr.burn_a * math.exp(pr.temp_sensitivity * (15 - pr.T_ref_C)) * kn * pr.c_star) \
        ** (1 / (1 - pr.burn_n))
    assert min(np.asarray(c["p"])[np.asarray(c["p"]) > 0]) == pytest.approx(p_kn, rel=0.02)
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
                "Монте-Карло", "Зона безопасности"):
        assert key in html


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
