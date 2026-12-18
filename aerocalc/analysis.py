"""Полный расчёт самолёта: последовательный запуск всех модулей."""
from __future__ import annotations

import datetime as dt
import math
import time

import numpy as np

from . import __version__
from .aerodynamics import Aerodynamics
from .economics import operating_economics
from .loads import vn_diagram
from .model import Aircraft
from .panel2d import polar, solve_airfoil
from .performance import Performance
from .stability import static_stability
from .stall import analyze_stall
from .structures import wing_fem


def jsonable(o):
    """Приведение numpy/inf/nan к JSON-совместимому виду."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def run_analysis(ac: Aircraft, modules=None) -> dict:
    """modules — подмножество {'aero','airfoil','performance','stall','loads','structures',
    'stability','economics'}; None — все."""
    t0 = time.time()
    warnings = ac.validate()
    mods = set(modules or ["aero", "airfoil", "performance", "stall", "loads", "structures",
                           "stability", "economics"])
    aero = Aerodynamics(ac)
    op = ac.operations
    m_cr = op.cruise_mach if op.cruise_mach > 0 else op.cruise_tas_kt * 0.514444 / 330
    res: dict = {
        "meta": {"program": "AeroCalc", "version": __version__,
                 "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                 "aircraft": ac.name, "description": ac.description, **ac.to_dict()["meta"]},
        "input": ac.to_dict(),
        "warnings": warnings,
    }
    res["aero"] = aero.summary(m_cr, op.cruise_altitude_m)
    cl, cd = aero.polar(m_cr, op.cruise_altitude_m)
    res["aero"]["polars"] = {}
    for cfg in ("clean", "takeoff", "landing"):
        m = m_cr if cfg == "clean" else 0.2
        h = op.cruise_altitude_m if cfg == "clean" else 0.0
        c1, d1 = aero.polar(m, h, cfg)
        res["aero"]["polars"][cfg] = {"CL": c1.tolist(), "CD": d1.tolist()}
    mach_rows = []
    for M in np.arange(0.3, min(max(m_cr + 0.15, 0.5), 0.95), 0.02):
        mach_rows.append({"mach": float(M), "CD": float(aero.cd(0.4, M, op.cruise_altitude_m))})
    res["aero"]["drag_rise"] = mach_rows

    if "airfoil" in mods:
        code = ac.wing.airfoil
        pol = polar(code, np.arange(-4, 11, 2.0), reynolds=6e6)
        cp_case = solve_airfoil(code, 4.0, 160)
        res["airfoil"] = {"code": code, "polar": pol,
                          "cp_alpha4": {"x": cp_case.x.tolist(), "cp": cp_case.cp.tolist(),
                                        "upper": cp_case.upper.tolist(), **cp_case.to_dict()}}
    perf = Performance(ac, aero)
    if "performance" in mods or "economics" in mods:
        res["performance"] = perf.run()
    if "stall" in mods:
        res["stall"] = analyze_stall(ac, aero, perf)
    vn = vn_diagram(ac, aero, perf)
    if "loads" in mods or "structures" in mods:
        res["loads"] = vn
    if "structures" in mods:
        res["structures"] = wing_fem(ac, aero, vn)
    if "stability" in mods:
        res["stability"] = static_stability(ac, aero)
    if "economics" in mods:
        res["economics"] = operating_economics(ac, res["performance"])
    res["summary"] = _summary(res)
    res["meta"]["runtime_s"] = time.time() - t0
    return jsonable(res)


def _summary(r: dict) -> dict:
    s = {}
    a = r["aero"]
    s["CD0"] = a["cd0_cruise"]
    s["L/D max"] = a["ld_max"]
    s["CLmax (чист./взл./пос.)"] = "{clean:.2f} / {takeoff:.2f} / {landing:.2f}".format(**a["clmax"])
    if "performance" in r:
        p = r["performance"]
        s["VS1 / VS0, kt EAS"] = f"{p['v_speeds_kt']['VS1_clean']:.0f} / {p['v_speeds_kt']['VS0_landing']:.0f}"
        s["Крейсер: V, kt / L/D"] = f"{p['cruise']['V_tas_kt']:.0f} / {p['cruise']['L_D']:.1f}"
        s["Расход в крейсере, кг/ч"] = p["cruise"]["fuel_flow_kg_h"]
        s["Практический потолок, м"] = p["climb"]["ceiling_service_m"]
        s["Vy у земли, фут/мин"] = p["climb"]["profile"][0]["roc_fpm"] if p["climb"]["profile"] else 0
        s["Дальность (макс. топливо), км"] = max(x["range_km"] for x in p["payload_range"])
        s["Взлётная дистанция, м"] = p["takeoff"]["field_length_m"]
        s["Посадочная дистанция, м"] = p["landing"]["field_length_m"]
    if "stall" in r:
        cs = r["stall"]["critical_section"]
        s["Начало срыва"] = f"{cs['pattern']} (η = {cs['eta_onset']:.2f})"
    if "loads" in r:
        s["n эксп. / n разр."] = f"{r['loads']['n_design_limit']:.2f} / {r['loads']['n_ultimate']:.2f}"
    if "structures" in r:
        st = r["structures"]
        crit = next(c for c in st["cases"] if c["name"] == st["critical_case"])
        s["Прочность крыла"] = st["status"]
        s["Мин. запас прочности (разр.)"] = crit["min_ms_ultimate"]
        s["f1 изгиб / кручение, Гц"] = f"{st['f_bending1_hz']:.2f} / {st['f_torsion1_hz']:.2f}"
    if "stability" in r:
        s["Запас устойчивости (зад. центр.), % САХ"] = 100 * r["stability"]["static_margin_aft"]
    if "economics" in r:
        e = r["economics"]
        s[f"Стоимость лётного часа, {e['currency']}"] = e["total_cost_per_hour"]
        s[f"Ставка чартера для окупаемости, {e['currency']}/ч"] = e["operator"]["required_rate_for_npv0"]
    return s
