"""Ветер и порывы, визуализация сечений CFD, МКЭ и анимации ветра в 3D-просмотрщике."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from aerocalc.aerodynamics import Aerodynamics
from aerocalc.ground import ground_analysis
from aerocalc.loads import vn_diagram
from aerocalc.model import Aircraft
from aerocalc.performance import Performance
from aerocalc.stability import static_stability
from aerocalc.wind import WindModel, crosswind_trim, dryden_params, dryden_series, kussner, one_minus_cos, wind_analysis

EX = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def light():
    ac = Aircraft.load(EX / "light_aircraft.json")
    a = Aerodynamics(ac)
    p = Performance(ac, a)
    st = static_stability(ac, a)
    vn = vn_diagram(ac, a, p)
    return ac, a, p, st, vn, wind_analysis(ac, a, p, st, vn, ground_analysis(ac, a))


def test_kussner_and_gust_shape():
    t = np.arange(0, 3, 0.01)
    g = one_minus_cos(t, 50.0, 10.0, 5.0)
    assert g.max() == pytest.approx(5.0, rel=1e-3) and g[t < 0.5].max() == 0
    step = np.where(t > 0.5, 1.0, 0.0)
    k = kussner(t, step, 50.0, 1.5)
    assert k[np.searchsorted(t, 0.52)] < 0.7 and k[-1] == pytest.approx(1.0, abs=0.01)   # нарастание подъёмной силы


def test_vertical_gust_close_to_pratt(light):
    vg = light[5]["vertical_gust"]
    for r in vg["rows"]:
        assert 0.75 < r["ratio"] < 1.25                     # динамический расчёт близок к формуле Пратта
    assert vg["rows"][0]["dn_peak"] > vg["rows"][2]["dn_peak"]   # порыв на VB сильнее, чем на VD
    tun = vg["tuning"]
    assert tun[-1]["dn_peak"] < 0.3 * max(x["dn_peak"] for x in tun)   # длинный порыв — самолёт «отслеживает»


def test_lateral_shear_turbulence(light):
    w = light[5]
    assert 5 < w["lateral_gust"]["beta_peak_deg"] < 25
    sh = w["wind_shear"]
    assert sh["V_min_kt"] < sh["V_app_kt"] - 10 and sh["h_loss_m"] > 10
    t = {(r["condition"], r["intensity"]): r for r in w["turbulence"]}
    for c in ("Заход на посадку", "Крейсер"):
        assert t[(c, "слабая")]["n_rms"] < t[(c, "умеренная")]["n_rms"] < t[(c, "сильная")]["n_rms"]
        assert t[(c, "сильная")]["phi_peak_deg"] < 30                # пилот удерживает крен


def test_dryden_statistics():
    p = dryden_params(300.0, "умеренная")
    assert p["sw"] == pytest.approx(0.1 * 30 * 0.514444, rel=1e-3) and p["su"] > p["sw"]
    g = dryden_series(np.arange(0, 600, 0.02), 40.0, p, seed=3)
    assert np.std(g["wg"][3000:]) == pytest.approx(p["sw"], rel=0.25)


def test_crosswind_and_ground(light):
    ac, a, p, st, vn, w = light
    cw = w["crosswind"]
    assert cw["ok"] and 6 < cw["limit_ms"] < 20 and cw["limit_reason"] == "руль направления"
    m = WindModel(ac, a, st, 150.0, 30.0, ac.mass.mlw, "landing")
    da, dr, phi = crosswind_trim(m.d, np.radians(8))
    assert phi > 0                                                   # крен в сторону ветра (крылом вниз)
    f = {r["wind_ms"]: r for r in w["field"]}
    assert f[10.0]["takeoff_roll_m"] < f[0.0]["takeoff_roll_m"] < f[-5.0]["takeoff_roll_m"]
    assert f[10.0]["landing_m"] < f[0.0]["landing_m"]
    assert f[0.0]["takeoff_roll_m"] == pytest.approx(p.takeoff()["ground_roll_m"])
    pk = w["parked"]
    assert pk["wind_overturn_ms"] < pk["wind_lift_empty_ms"] < pk["wind_lift_mtow_ms"]
    an = {x["name"][:8] for x in w["animations"]}
    assert len(w["animations"]) == 5 and "Боковой " in an


def test_viewer_has_slices_fem_wind(tmp_path):
    from aerocalc.viewer import write_viewer
    ac = Aircraft.load(EX / "uav_twin_boom.json")
    out = tmp_path / "v.html"
    write_viewer(ac, out, n_lines=20)
    h = out.read_text(encoding="utf-8")
    d = json.loads(re.search(r"const D = (\{.*?\});\n", h, re.S).group(1).replace("<\\/", "</"))
    c = d["cases"][0]["slices"]
    assert len(c["sections"]) == 4 and len(c["cross"]) == 2
    assert d["fem"]["cases"] and len(d["fem"]["modes"]) == 6 and len(d["fem"]["y"]) == len(d["fem"]["cases"][0]["vm"])
    assert len(d["wind"]["anims"]) == 5 and d["wind"]["summary"]["crosswind_limit_ms"] > 0
    for k in ("МКЭ: деформации", "Ветер: порывы", "uniform int flt"):
        assert k in h


def test_cli_wind_and_full_analysis(tmp_path):
    from aerocalc.analysis import run_analysis
    from aerocalc.cli import main
    assert main(["wind", str(EX / "light_aircraft.json"), "-o", str(tmp_path), "--no-viewer"]) == 0
    assert "Ветер, порывы и турбулентность" in (tmp_path / "report.html").read_text(encoding="utf-8")
    r = run_analysis(Aircraft.load(EX / "light_aircraft.json"), ["aero", "performance", "stability", "wind"])
    assert "animations" not in r["wind"]
    rows = [x for x in r["datasheet"] if x["group"] == "Ветер и турбулентность"]
    assert len(rows) == 6 and all(x["value"] not in ("", "—") for x in rows)
