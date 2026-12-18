"""Подбор (регулировка) диаметра воздушного винта.

Для каждого диаметра из диапазона пересчитываются: тяга на месте, вертикальная скорость у земли,
разбег и взлётная дистанция, КПД и расход топлива в крейсере, число Маха конца лопасти, зазор винта
до земли и угол касания (толкающий), а при старте с направляющей — зазоры винта до струи и корпуса
ускорителя и до направляющей.

Компромисс по диаметру: с ростом D уменьшаются индуктивные потери (тяга и КПД растут), но растут
профильная мощность лопастей (~D⁵ при постоянных оборотах), число Маха конца лопасти (волновые
потери, шум) и падают зазоры. Ограничения: Mконца в крейсере ≤ 0.85 и на месте ≤ tip_mach_static_max,
зазоры по CS-23.925 и требованиям пиростарта. Оптимум — по выбранной цели среди допустимых диаметров.
"""
from __future__ import annotations

import copy

import numpy as np

from .aerodynamics import Aerodynamics
from .ground import ground_analysis
from .model import Aircraft, cruise_speed
from .performance import Performance
from .propulsion import TIP_MACH_CRIT
from .units import KT

GOALS = {
    "climb": ("максимальная вертикальная скорость у земли", "roc_ms", max),
    "takeoff": ("минимальная взлётная дистанция", "takeoff_m", min),
    "cruise": ("минимальный расход топлива в крейсере", "fuel_cruise_kg_h", min),
    "static": ("максимальная тяга на месте (старт)", "static_thrust_N", max),
}
TIP_MACH_STATIC_MAX = 0.85
KEY_RU = {"roc_ms": ("Vy у земли", "м/с"), "takeoff_m": ("взлётная дистанция", "м"),
          "fuel_cruise_kg_h": ("расход в крейсере", "кг/ч"), "static_thrust_N": ("тяга на месте", "Н")}


def _with_diameter(ac: Aircraft, D: float, rpm: float | None) -> Aircraft:
    a = copy.deepcopy(ac)
    a.propulsion.prop_diameter = float(D)
    if rpm:
        a.propulsion.prop_rpm = float(rpm)
    return a


def evaluate(ac: Aircraft, aero: Aerodynamics | None = None, pyro: bool = True) -> dict:
    """Характеристики винтового самолёта, зависящие от диаметра винта (текущие исходные данные)."""
    aero = aero or Aerodynamics(ac)
    perf = Performance(ac, aero)
    eng = perf.engine
    p, op, m = ac.propulsion, ac.operations, ac.mass
    h_c = op.cruise_altitude_m
    Vc = cruise_speed(ac)
    Tc, _ = perf.drag(Vc, h_c, m.mtow * 0.96)
    pdat = eng.propeller_data(Vc, h_c, Tc)
    roc, v_y = perf.roc_max(0.0, m.mtow)
    to = perf.takeoff()
    T_av = eng.thrust(Vc, h_c)
    row = {
        "diameter_m": p.prop_diameter, "rpm": p.prop_rpm,
        "static_thrust_N": eng.static_thrust_sl(),
        "roc_ms": roc, "vy_kt": v_y / KT,
        "takeoff_m": float(to["distance_to_obstacle_m"]), "ground_roll_m": float(to["ground_roll_m"]),
        "eta_cruise": pdat["cruise"]["eta"],
        "fuel_cruise_kg_h": eng.fuel_flow(Tc, Vc, h_c) * 3600 if T_av >= Tc else None,
        "cruise_thrust_margin": T_av / Tc - 1 if Tc > 0 else None,
        "tip_mach_static": pdat["static"]["tip_mach"], "tip_mach_cruise": pdat["cruise"]["tip_mach"],
        "profile_loss_static_kW": pdat["static"]["profile_loss_kW"],
        "disc_loading_N_m2": pdat["disc_loading_N_m2"],
    }
    limits = []
    if row["tip_mach_cruise"] > TIP_MACH_CRIT:
        limits.append(f"Mконца в крейсере {row['tip_mach_cruise']:.2f} > {TIP_MACH_CRIT}")
    if row["tip_mach_static"] > TIP_MACH_STATIC_MAX:
        limits.append(f"Mконца на месте {row['tip_mach_static']:.2f} > {TIP_MACH_STATIC_MAX}")
    if row["fuel_cruise_kg_h"] is None:
        limits.append("не хватает тяги на крейсерском режиме")
    if ac.gear.type != "none":
        g = ground_analysis(ac, aero)
        pr = g.get("prop", {})
        row["ground_clearance_m"] = pr.get("static_clearance_m")
        row["ground_required_m"] = pr.get("required_m")
        row["strike_attitude_deg"] = pr.get("strike_attitude_deg")
        for c in g["checks"]:
            if "винт" in c["name"].lower() and not c["ok"]:
                limits.append(f"{c['name']}: {c['value']}")
    if pyro and ac.launch.type == "rail" and ac.propulsion.engines == 1:
        from .pyro.checks import _prop_disc, plume
        from .pyro.config import config_from_aircraft
        from .pyro.motor import motor_curve
        cfg = config_from_aircraft(ac)
        pl = plume(cfg, motor_curve(cfg.motor, cfg.environment.temperature_C))
        pp = pl.get("prop", {})
        rq = cfg.requirements.min_prop_clearance_m
        eng_p = _prop_disc(cfg)[0]
        rail = eng_p.z - cfg.engine.prop_diameter_m / 2 - cfg.launcher.rail_z_m
        row.update({"plume_clearance_m": pp.get("clearance_m"),
                    "booster_body_clearance_m": pp.get("booster_body_clearance_m"),
                    "rail_clearance_m": rail, "pyro_required_m": rq})
        if pp.get("applicable") and pp["clearance_m"] < rq:
            limits.append(f"струя ускорителя попадает в винт (зазор {pp['clearance_m']:.2f} м)")
        if pp.get("booster_body_clearance_m") is not None and pp["booster_body_clearance_m"] < rq:
            limits.append(f"корпус ускорителя у диска винта (зазор {pp['booster_body_clearance_m']:.2f} м)")
        if rail < rq:
            limits.append(f"винт у направляющей (зазор {rail:.2f} м)")
    row["limits"] = limits
    row["ok"] = not limits
    return row


def prop_sweep(ac: Aircraft, aero: Aerodynamics | None = None, d_min: float | None = None,
               d_max: float | None = None, n: int = 15, rpm: float | None = None, goal: str = "climb",
               pyro: bool = True) -> dict:
    """Перебор диаметров винта, допустимый диапазон и оптимальный диаметр по цели goal."""
    if ac.propulsion.type != "propeller":
        raise ValueError("подбор диаметра — только для винтовой силовой установки (propulsion.type = propeller)")
    if goal not in GOALS:
        raise ValueError(f"goal: одно из {', '.join(GOALS)}")
    aero = aero or Aerodynamics(ac)
    p = ac.propulsion
    D0 = p.prop_diameter
    lo = d_min or p.prop_d_min or 0.6 * D0
    hi = d_max or p.prop_d_max or 1.4 * D0
    if not 0 < lo < hi:
        raise ValueError("диапазон диаметров: 0 < d_min < d_max")
    Ds = sorted(set(np.round(np.linspace(lo, hi, max(n, 3)), 3).tolist()) | ({round(D0, 3)} if lo <= D0 <= hi else set()))
    rows = [evaluate(_with_diameter(ac, D, rpm), aero, pyro) for D in Ds]
    current = evaluate(_with_diameter(ac, D0, rpm), aero, pyro)
    ok = [r for r in rows if r["ok"]]
    optima = {}
    for g, (label, key, fn) in GOALS.items():
        cand = [r for r in ok if r[key] is not None]
        if cand:
            best = fn(cand, key=lambda r: r[key])
            optima[g] = {"label": label, "diameter_m": best["diameter_m"], "value": float(best[key]), "key": key,
                         "unit": KEY_RU[key][1]}
    rec = optima.get(goal)
    out = {"goal": goal, "goal_label": GOALS[goal][0], "rpm": rpm or p.prop_rpm, "current": current,
           "rows": rows, "optima": optima,
           "feasible_range_m": [min(r["diameter_m"] for r in ok), max(r["diameter_m"] for r in ok)] if ok else None,
           "recommended_m": rec["diameter_m"] if rec else None}
    notes = []
    if not ok:
        notes.append("Ни один диаметр из диапазона не проходит ограничения — измените обороты (редуктор), "
                     "число лопастей, положение винта или шасси")
    else:
        lim_lo = next((r["limits"] for r in rows if not r["ok"] and r["diameter_m"] < out["feasible_range_m"][0]), None)
        lim_hi = next((r["limits"] for r in rows if not r["ok"] and r["diameter_m"] > out["feasible_range_m"][1]), None)
        out["limit_low"] = lim_lo[0] if lim_lo else None
        out["limit_high"] = lim_hi[0] if lim_hi else None
        if rec and abs(rec["diameter_m"] - D0) > 0.02 * D0:
            key = GOALS[goal][1]
            c, b = current[key], rec["value"]
            if c is not None and b is not None:
                lab, unit = KEY_RU[key]
                notes.append(f"По цели «{GOALS[goal][0]}» лучше D = {rec['diameter_m']:.2f} м вместо {D0:.2f} м "
                             f"({lab}: {c:.3g} → {b:.3g} {unit})")
        if not current["ok"]:
            notes.append("Текущий диаметр не проходит ограничения: " + "; ".join(current["limits"]))
    out["notes"] = notes
    return out


def apply_diameter(ac_dict: dict, D: float, rpm: float | None = None) -> dict:
    """Записать диаметр (и обороты) в исходные данные самолёта (словарь JSON)."""
    d = copy.deepcopy(ac_dict)
    d.setdefault("propulsion", {})["prop_diameter"] = round(float(D), 3)
    if rpm:
        d["propulsion"]["prop_rpm"] = float(rpm)
    return d
