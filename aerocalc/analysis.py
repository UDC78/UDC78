"""Полный расчёт самолёта: последовательный запуск всех модулей."""
from __future__ import annotations

import datetime as dt
import math
import time

import numpy as np

from . import __version__
from .aerodynamics import Aerodynamics
from .design import constraint_analysis, mission_analysis, weight_analysis
from .dynamics import analyze_dynamics
from .fatigue import fatigue_analysis
from .flutter import flutter_analysis
from .maneuver import analyze_maneuver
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


ALL_MODULES = ["aero", "airfoil", "flow", "propulsion", "performance", "maneuver", "design", "stall",
               "loads", "structures", "aeroelastic", "fatigue", "stability", "dynamics", "wind", "tail", "ground",
               "propsize", "launch", "pyro"]


def run_analysis(ac: Aircraft, modules=None, quick: bool = False) -> dict:
    """modules — подмножество ALL_MODULES; None — все. quick — быстрый полный расчёт пиростарта."""
    t0 = time.time()
    warnings = ac.validate()
    mods = set(modules or ALL_MODULES)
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
        res["airfoil"].update(_airfoil_viscous(ac, aero))
        res["warnings"] = res["warnings"] + res["airfoil"]["notes"]
    if "flow" in mods:
        from .flow3d import flow_summary
        res["flow"] = flow_summary(ac, aero)
        res["warnings"] = res["warnings"] + res["flow"]["warnings"]
    perf = Performance(ac, aero)
    if "propulsion" in mods:
        res["propulsion"] = _propulsion(ac, perf)
        if "propeller" in res["propulsion"]:
            res["warnings"] = res["warnings"] + res["propulsion"]["propeller"]["notes"]
    if "performance" in mods:
        res["performance"] = perf.run()
    if "maneuver" in mods:
        res["maneuver"] = analyze_maneuver(ac, perf)
    if "stall" in mods:
        res["stall"] = analyze_stall(ac, aero, perf)
    vn = vn_diagram(ac, aero, perf)
    if "design" in mods:
        res["design"] = {"constraint": constraint_analysis(ac, aero, perf),
                         "mission": mission_analysis(ac, perf),
                         "weights": weight_analysis(ac, aero, vn["n_ultimate"], perf, vn["speeds_kt"]["VD"])}
    if mods & {"loads", "structures", "fatigue"}:
        res["loads"] = vn
    fem = None
    if mods & {"structures", "fatigue"}:
        fem = wing_fem(ac, aero, vn)
        res["structures"] = fem
    if "aeroelastic" in mods:
        res["flutter"] = flutter_analysis(ac, aero, vn["speeds_kt"]["VD"])
    if "fatigue" in mods:
        res["fatigue"] = fatigue_analysis(ac, fem, vn)
    stab = static_stability(ac, aero) if mods & {"stability", "dynamics", "launch", "wind"} else None
    if "stability" in mods:
        res["stability"] = stab
    if "ground" in mods:
        from .ground import ground_analysis
        res["ground"] = ground_analysis(ac, aero)
    if "propsize" in mods and ac.propulsion.type == "propeller":
        from .propsize import prop_sweep
        res["prop_sizing"] = prop_sweep(ac, aero, goal=ac.propulsion.prop_sizing_goal if ac.propulsion.prop_sizing_goal in ("climb", "takeoff", "cruise", "static") else "climb")
        if not res["prop_sizing"]["current"]["ok"]:
            res["warnings"] = res["warnings"] + [
                "Диаметр винта: " + "; ".join(res["prop_sizing"]["current"]["limits"])]
    if "dynamics" in mods:
        res["dynamics"] = analyze_dynamics(ac, aero, stab)
    if "wind" in mods:
        from .wind import wind_analysis
        gr = res.get("ground")
        if gr is None and ac.gear.type != "none":
            from .ground import ground_analysis
            gr = ground_analysis(ac, aero)
        w = wind_analysis(ac, aero, perf, stab, vn, gr)
        w.pop("animations")
        res["wind"] = w
        res["warnings"] = res["warnings"] + [f"Ветер: {x}" for x in w["warnings"]]
    if "tail" in mods:
        from .tail_arm import tail_analysis
        res["tail"] = tail_analysis(ac, aero, vn)
        if "booms" in res["tail"]:
            res["warnings"] = res["warnings"] + res["tail"]["booms"]["notes"]
    if "launch" in mods and ac.launch.type != "none":
        from .launch import launch_analysis
        res["launch"] = launch_analysis(ac, aero, perf, stab)
    if "pyro" in mods and ac.launch.type == "rail":
        from .pyro import config_from_aircraft, run_pyro
        res["pyro"] = run_pyro(config_from_aircraft(ac), quick=quick)
        res["warnings"] = res["warnings"] + [f"Пиростарт: {w}" for w in res["pyro"]["warnings"]]
    from .datasheet import datasheet
    res["summary"] = _summary(res)
    res["datasheet"] = datasheet(res, ac)
    res["meta"]["runtime_s"] = time.time() - t0
    return jsonable(res)


def _airfoil_viscous(ac, aero) -> dict:
    """Геометрия профиля и вязкие поляры (NeuralFoil ≈ XFOIL) при Re сваливания и крейсера."""
    from .airfoils import get_airfoil
    from .atmosphere import isa
    from .model import cruise_speed
    from .neuralfoil import viscous_polar
    from .units import G0
    af = get_airfoil(ac.wing.airfoil)
    c = aero.pf.mac
    at0 = isa(0.0)
    vs = math.sqrt(2 * ac.mass.mtow * G0 / (at0.rho * ac.wing.area * aero.clmax("clean")))
    re_s = at0.rho * 1.2 * vs * c / at0.mu
    atc = isa(ac.operations.cruise_altitude_m)
    re_c = atc.rho * cruise_speed(ac) * c / atc.mu
    pols = [viscous_polar(ac.wing.airfoil, re) for re in (re_s, re_c)]
    for p_, lab in zip(pols, ("взлёт/посадка (1.2·VS, H = 0)", "крейсер")):
        p_["label"] = lab
    notes = []
    cl2 = pols[0]["cl_max"]
    if abs(cl2 - ac.wing.airfoil_clmax) > 0.25:
        notes.append(f"wing.airfoil_clmax = {ac.wing.airfoil_clmax:.2f}, а по вязкой поляре профиля {af.name} "
                     f"при Re = {re_s:.2e} Clmax ≈ {cl2:.2f} (aerocalc airfoil-use задаёт его)")
    if min(p_["min_confidence"] for p_ in pols) < 0.5:
        notes.append(f"Профиль {af.name}: часть точек поляры вне области обучения нейросети (достоверность < 0.5) — "
                     "проверьте в XFOIL/ANSYS")
    xs = af.x
    return {"name": af.name, "title": af.title, "properties": af.properties(),
            "shape": {"x": xs.tolist(), "yu": af.yu.tolist(), "yl": af.yl.tolist()},
            "re_stall": re_s, "re_cruise": re_c, "viscous": pols, "notes": notes}


def _propulsion(ac, perf) -> dict:
    eng = perf.engine
    ab = ac.propulsion.type == "afterburning"
    alts = [0.0, 3000.0, 6000.0, 9000.0, 11000.0, 15000.0]
    m_top = 2.0 if ab else (0.9 if ac.propulsion.type == "turbofan" else 0.6)
    machs = [round(m, 2) for m in np.linspace(0.0, m_top, 11)]
    settings = ["max", "mil"] if ab else ["max"]
    out = {"type": ac.propulsion.type, "n_engines": ac.propulsion.engines,
           "static_thrust_sl_N": eng.static_thrust_sl(),
           "decks": {st: eng.deck(machs, alts, st) for st in settings}}
    if ac.propulsion.type == "propeller":
        from .model import cruise_speed
        op = ac.operations
        Vc = cruise_speed(ac)
        Tc, _ = perf.drag(Vc, op.cruise_altitude_m, ac.mass.mtow * 0.96)
        out["propeller"] = eng.propeller_data(Vc, op.cruise_altitude_m, Tc)
        out["power_lapse"] = [{"h_m": h, "power_kW": eng.shaft_power(h) / 1e3} for h in alts]
    return out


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
    for key, fn in _SUMMARY_EXTRA:
        if key == "launch" and "pyro" in r:
            continue                       # полный расчёт пиростарта заменяет упрощённый в сводке
        if key in r:
            try:
                s.update(fn(r[key]))
            except (KeyError, TypeError, ValueError, StopIteration):
                pass
    return s
def _sum_maneuver(m):
    d = m["doghouse"]
    out = {"Угл. скорость разворота: предельная / установившаяся, °/с":
           f"{d['max_instantaneous_rate']['deg_s']:.1f} / "
           f"{(d.get('max_sustained_rate') or {}).get('deg_s', 0):.1f}"}
    if (m.get("rutowski") or {}).get("reachable"):
        out["Мин. время набора (Рутовски), с"] = m["rutowski"]["time_s"]
    return out


def _sum_design(d):
    ms = d["mission"]
    if ms["result_kind"] is None:
        first = {"Боевая задача (фикс. профиль)": f"{'выполнима' if ms['feasible'] else 'НЕ выполнима'}, "
                 f"топливо {ms['fuel_used_kg']:.0f} из {ms['fuel_loaded_kg']:.0f} кг, {ms['block_time_h']:.1f} ч"}
    else:
        kind = "Радиус действия" if ms["result_kind"] == "radius" else "Дальность (задача)"
        first = {f"{kind}, км": ms["result_km"]}
    return {**first,
            "Масса пустого: оценка класса II, отклонение %": d["weights"]["difference_pct"],
            "Требования (диаграмма ограничений)": "выполнены" if d["constraint"]["all_ok"] else "НЕ все выполнены"}


def _sum_dynamics(dy):
    worst = []
    for c in dy["conditions"]:
        lv = dict(c["levels"])
        if "sas" in c:
            lv["short_period"] = c["sas"]["level_short_period"]
        if "yaw_damper" in c:
            lv["dutch_roll"] = c["yaw_damper"]["level_dutch_roll"]
        worst.append(max(lv.values()))
    sas = [c["name"] for c in dy["conditions"] if "sas" in c or "yaw_damper" in c]
    return {"Худший уровень управляемости (с САУ), MIL-F-8785C": max(worst),
            "Нужна САУ/ЭДСУ на режимах": ", ".join(sas) if sas else "нет"}


def _sum_tail(t):
    out = {"Плечо ГО / ВО, м": f"{t['htail_arm_m']:.2f} / {t['vtail_arm_m']:.2f}"}
    if "booms" in t:
        b = t["booms"]
        out["Хвостовые балки: масса, кг / f изгиба, Гц"] = f"{b['mass_total_kg']:.1f} / {b['f_bending_hz']:.1f}"
    return out


def _sum_launch(lc):
    if "ground" in lc:
        g = lc["ground"]
        return {"Разбег с ускорителями / без, м": f"{g['ground_roll_rato_m']:.0f} / {g['ground_roll_normal_m']:.0f}"}
    n = lc["nominal"]
    out = {"Пиростарт": "обеспечен" if n["ok"] else "НЕ обеспечен",
           "Пиростарт: V схода / к выгоранию, kt": f"{n['rail_exit']['V_kt']:.0f} / {n['burnout']['V_kt']:.0f}",
           "Пиростарт: nx max": n["n_x_max"]}
    if lc["required"]["found"]:
        out["Потребная тяга ускорителей, Н"] = lc["required"]["thrust_N"]
    return out


def _sum_ground(g):
    if g["type"] == "none":
        return {}
    return {"Шасси: проверки геометрии": "выполнены" if g["ok"] else
            "НЕ выполнены: " + "; ".join(c["name"] for c in g["checks"] if not c["ok"])}


def _sum_pyro(p):
    return {"Пиростарт (полный расчёт)": p["summary"]["Итог"],
            "Пиростарт: вероятность успеха": p["summary"].get("Вероятность успешного старта (Монте-Карло)", "—")}


def _sum_prop(pr):
    if "propeller" not in pr:
        return {}
    pp = pr["propeller"]
    return {"Винт: тяга на месте, Н / КПД в крейсере": f"{pp['static']['thrust_N'] * pr['n_engines']:.0f} / "
                                                      f"{pp['cruise']['eta']:.2f}"}


def _sum_propsize(ps):
    rec = ps.get("recommended_m")
    rng = ps.get("feasible_range_m")
    return {"Винт: диаметр текущий / рекомендуемый, м": f"{ps['current']['diameter_m']:.2f} / "
                                                         + (f"{rec:.2f}" if rec else "—"),
            "Винт: допустимый диаметр, м": f"{rng[0]:.2f}…{rng[1]:.2f}" if rng else "нет"}


def _sum_stab_power(sb):
    if not sb.get("power"):
        return {}
    return {"Запас устойчивости на взлётной мощности, % САХ": 100 * sb["power"]["static_margin_aft_power_on"]}


_SUMMARY_EXTRA = [
    ("propulsion", _sum_prop),
    ("prop_sizing", _sum_propsize),
    ("stability", _sum_stab_power),
    ("ground", _sum_ground),
    ("pyro", _sum_pyro),
    ("maneuver", _sum_maneuver),
    ("design", _sum_design),
    ("flutter", lambda f: {"V флаттера / требуется, kt EAS":
                           f"{f['flutter_speed_eas_kt'] or float('inf'):.0f} / {f['required_eas_kt']:.0f}"}),
    ("fatigue", lambda f: {"Безопасный ресурс, ч": f["safe_life_h"],
                           "Интервал осмотров (рост трещины), ч": f["crack"]["inspection_interval_h"]}),
    ("dynamics", _sum_dynamics),
    ("tail", _sum_tail),
    ("launch", _sum_launch),
]
