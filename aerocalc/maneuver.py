"""Энергетическая манёвренность (E-M theory, Boyd–Christie):
поля удельной избыточной мощности Ps на плоскости H–M, «доммик» виража
(угловая скорость разворота vs M с изолиниями Ps, ограничениями по CLmax и n),
угловая скорость установившегося и форсированного виража, скорость «угла»,
минимальное время набора высоты/энергии (метод Рутовски), время разгона.
"""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import isa
from .units import G0, KT


def combat_mass(ac) -> float:
    m = ac.mass
    if ac.operations.certification == "MIL":
        return m.oew + 0.5 * m.max_fuel + 0.25 * m.max_payload
    return m.mtow - 0.3 * m.max_fuel


def _mach_max(perf):
    """Максимальное число Маха по ограничениям VMO/MMO во всём диапазоне высот."""
    return max(perf.v_limit(h) / isa(h).a for h in (0, 5000, 11000, 15000))


def ps_map(perf, W, n=1.0, setting="max", h_max=None):
    ac = perf.ac
    machs = np.linspace(0.05, min(_mach_max(perf) * 1.02, 2.6), 60)
    h_max = h_max or 20000.0
    alts = np.linspace(0, h_max, 41)
    PS = np.full((len(alts), len(machs)), np.nan)
    clmax = perf.aero.clmax()
    for i, h in enumerate(alts):
        at = isa(h)
        vlim = perf.v_limit(h)
        for j, M in enumerate(machs):
            V = M * at.a
            if V > vlim * 1.001:
                continue
            q = 0.5 * at.rho * V**2
            if n * W * G0 > q * ac.wing.area * clmax:
                continue
            PS[i, j] = perf.ps(V, h, W, setting, n)
    return {"mach": machs.tolist(), "h_m": alts.tolist(), "ps": PS.tolist(), "n": n, "setting": setting}


def doghouse(perf, W, h, setting="max"):
    ac = perf.ac
    at = isa(h)
    S = ac.wing.area
    clmax = perf.aero.clmax()
    nlim = perf.n_limit()
    vlim = perf.v_limit(h)
    machs = np.linspace(0.15, min(vlim / at.a, 2.5), 70)
    ns = np.linspace(1.0, nlim, 40)
    rate = np.zeros((len(ns), len(machs)))
    PS = np.full_like(rate, np.nan)
    inst, sust, n_inst, n_sust = [], [], [], []
    for j, M in enumerate(machs):
        V = M * at.a
        q = 0.5 * at.rho * V**2
        n_cl = q * S * clmax / (W * G0)
        n_i = min(n_cl, nlim)
        n_inst.append(n_i)
        inst.append(math.degrees(G0 * math.sqrt(max(n_i**2 - 1, 0)) / V))
        for i, n in enumerate(ns):
            rate[i, j] = math.degrees(G0 * math.sqrt(max(n * n - 1, 0)) / V)
            if n <= n_i:
                PS[i, j] = perf.ps(V, h, W, setting, n)
        # установившийся вираж: Ps = 0
        lo, hi = 1.0, n_i
        if perf.ps(V, h, W, setting, 1.0) <= 0:
            n_s = float("nan")
        elif perf.ps(V, h, W, setting, n_i) >= 0:
            n_s = n_i
        else:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if perf.ps(V, h, W, setting, mid) > 0:
                    lo = mid
                else:
                    hi = mid
            n_s = lo
        n_sust.append(n_s)
        sust.append(math.degrees(G0 * math.sqrt(max(n_s**2 - 1, 0)) / V) if n_s == n_s else float("nan"))
    vc = math.sqrt(2 * nlim * W * G0 / (at.rho * S * clmax))       # скорость «угла»
    k_i = int(np.nanargmax(inst))
    sust_arr = np.array(sust)
    k_s = int(np.nanargmax(sust_arr)) if np.isfinite(sust_arr).any() else 0
    return {
        "h_m": h, "mach": machs.tolist(), "n_grid": ns.tolist(), "rate_grid": rate.tolist(),
        "ps_grid": PS.tolist(), "instantaneous_rate_deg_s": inst, "sustained_rate_deg_s": sust,
        "n_instantaneous": n_inst, "n_sustained": n_sust,
        "corner_speed_kt": vc / KT, "corner_mach": vc / at.a,
        "max_instantaneous_rate": {"deg_s": inst[k_i], "mach": float(machs[k_i])},
        "max_sustained_rate": {"deg_s": float(sust_arr[k_s]) if np.isfinite(sust_arr).any() else 0.0,
                               "mach": float(machs[k_s]), "n": float(n_sust[k_s])
                               if np.isfinite(sust_arr).any() else 1.0},
    }


def rutowski(perf, W, setting="max", target_h=None, target_mach=None):
    """Минимальное время набора удельной энергии: на каждом уровне He выбирается
    точка с максимальным Ps (метод Рутовски)."""
    ac = perf.ac
    op = ac.operations
    target_h = target_h or op.cruise_altitude_m
    target_mach = target_mach or (op.cruise_mach if op.cruise_mach > 0 else 0.3)
    He_target = target_h + (target_mach * isa(target_h).a) ** 2 / (2 * G0)
    path, t, He = [], 0.0, None
    levels = np.linspace(500, He_target, 40)
    prev_ps = None
    prev_He = 0.0
    for He in levels:
        best = None
        for h in np.linspace(0, min(He, 20000), 45):
            V = math.sqrt(max(2 * G0 * (He - h), 1.0))
            if V < 1.15 * perf.v_stall(W, h) or V > perf.v_limit(h):
                continue
            ps = perf.ps(V, h, W, setting)
            if best is None or ps > best[0]:
                best = (ps, h, V)
        if best is None or best[0] <= 0:
            return {"reachable": False, "path": path, "time_s": None, "He_target_m": He_target}
        if prev_ps is not None:
            t += (He - prev_He) / (0.5 * (best[0] + prev_ps))
        else:
            t += He / best[0]
        prev_ps, prev_He = best[0], He
        path.append({"He_m": float(He), "h_m": best[1], "mach": best[2] / isa(best[1]).a,
                     "ps_ms": best[0], "time_s": t})
    return {"reachable": True, "path": path, "time_s": t, "He_target_m": He_target,
            "target_h_m": target_h, "target_mach": target_mach}


def acceleration(perf, W, h, m1, m2, setting="max"):
    at = isa(h)
    V, V2 = m1 * at.a, m2 * at.a
    t, dt, rows = 0.0, 0.25, []
    while V < V2 and t < 900:
        a = perf.excess(V, h, W, setting) / W
        if a <= 0:
            return {"h_m": h, "from": m1, "to": m2, "time_s": None, "reached_mach": V / at.a}
        V += a * dt
        t += dt
        rows.append(V / at.a)
    return {"h_m": h, "from": m1, "to": m2, "time_s": t, "reached_mach": V / at.a}


def analyze_maneuver(ac, perf) -> dict:
    W = combat_mass(ac)
    op = ac.operations
    h_c = op.combat_altitude_m or 0.5 * op.cruise_altitude_m
    ab = ac.propulsion.type == "afterburning"
    mmax = _mach_max(perf)
    res = {
        "mass_kg": W, "combat_altitude_m": h_c,
        "thrust_to_weight_sl": perf.thrust(0, 0, "max") / (W * G0),
        "wing_loading_kg_m2": W / ac.wing.area,
        "ps_map_1g": ps_map(perf, W, 1.0),
        "ps_map_ng": ps_map(perf, W, min(5.0, perf.n_limit())),
        "doghouse": doghouse(perf, W, h_c),
        "rutowski": rutowski(perf, W),
        "accelerations": [],
    }
    if ab:
        res["doghouse_mil"] = doghouse(perf, W, h_c, "mil")
    a_c = isa(h_c).a
    cases = [(h_c, 1.3 * perf.v_stall(W, h_c) / a_c, 0.9 * min(perf.v_limit(h_c) / a_c, mmax))]
    if mmax > 1.25:
        cases += [(op.cruise_altitude_m, 0.8, 1.2), (op.cruise_altitude_m, 0.9, min(1.6, mmax))]
    for h, m1, m2 in cases:
        if m2 > m1 + 0.02:
            res["accelerations"].append(acceleration(perf, W, h, round(m1, 2), round(m2, 2)))
    return res
