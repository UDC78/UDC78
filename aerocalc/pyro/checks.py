"""Инженерные проверки пиростарта: прочность корпуса двигателя, струя ускорителя (оперение и
опасная зона за ПУ), отделение сброшенного корпуса от оперения, прочность направляющей."""
from __future__ import annotations

import math

import numpy as np

from ..units import G0
from .engine import EngineModel
from .sim import air_density

PLUME_HALF_ANGLE_DEG = 15.0     # полуугол расширения струи (начальный участок)
JET_K = 7.0                     # u_ось(x) ≈ K·√(F/ρ)/x — затопленная турбулентная струя


def case_strength(cfg, curves: dict, thrust_pct: float) -> dict | None:
    """Корпус ускорителя как тонкостенная оболочка: σ_окр = p·(D − 2t)/(2t)."""
    m = cfg.motor
    if not (m.case_outer_diameter_m > 0 and m.case_wall_m > 0 and m.case_sigma_b_MPa > 0):
        return None
    D, t = m.case_outer_diameter_m, m.case_wall_m
    p_burst = 2 * t * m.case_sigma_b_MPa / (D - 2 * t)
    pcs = {T: c.get("pc_max_MPa") for T, c in curves.items() if c.get("pc_max_MPa")}
    if pcs:
        T_hot = max(pcs, key=pcs.get)
        p_max = pcs[T_hot]
        basis = f"макс. давление в камере при {T_hot:.0f} °C (расчёт внутренней баллистики)"
    else:
        p_max = m.case_mass_max_pressure_MPa
        basis = "допустимое давление (MEOP): давление в камере по таблице тяги не рассчитывается"
    # разброс давления: p ~ F, 3σ тяги (для MEOP — уже предельное значение)
    p_design = p_max * (1 + 3 * thrust_pct / 100) if pcs else p_max
    fs = p_burst / p_design
    sigma = p_design * (D - 2 * t) / (2 * t)
    return {"D_m": D, "wall_m": t, "sigma_b_MPa": m.case_sigma_b_MPa, "p_max_MPa": p_max, "basis": basis,
            "p_design_MPa": p_design, "p_burst_MPa": p_burst, "hoop_stress_MPa": sigma,
            "safety_factor": fs, "required_safety_factor": m.case_safety_factor,
            "meop_MPa": m.case_mass_max_pressure_MPa, "meop_ok": p_design <= m.case_mass_max_pressure_MPa if pcs else None,
            "ok": fs >= m.case_safety_factor,
            "wall_required_m": m.case_safety_factor * p_design * D / (2 * m.case_sigma_b_MPa + 2 * m.case_safety_factor * p_design)}


def _nozzle_exit_d(cfg, curve) -> float:
    m = cfg.motor
    if m.nozzle_exit_diameter_m > 0:
        return m.nozzle_exit_diameter_m
    if m.mode == "grain":
        return m.nozzle.throat_diameter_m * math.sqrt(m.nozzle.expansion_ratio)
    return 0.6 * m.case_diameter_m


def _prop_disc(cfg, n: int = 11):
    """Точки диска винта в плоскости симметрии (связанные оси) или None."""
    if cfg.engine.type != "piston":
        return None
    eng = EngineModel(cfg, air_density(cfg.environment), cfg.environment.altitude_m)
    R = cfg.engine.prop_diameter_m / 2
    return eng, [(eng.x, eng.z + f * R) for f in np.linspace(-1, 1, n)]


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def _plume_clear(cfg, curve, pts):
    m = cfg.motor
    de = _nozzle_exit_d(cfg, curve)
    ang = math.radians(m.angle_deg)
    nx = m.x_from_cg_m - 0.5 * m.case_length_m * math.cos(ang)
    nz = m.z_from_cg_m - 0.5 * m.case_length_m * math.sin(ang)
    ux, uz = -math.cos(ang), -math.sin(ang)
    tg = math.tan(math.radians(PLUME_HALF_ANGLE_DEG))
    best = None
    for px, pz in pts:
        dx, dz = px - nx, pz - nz
        s = dx * ux + dz * uz
        if s <= 0:
            continue
        d = abs(dx * uz - dz * ux)
        clr = d - (de / 2 + s * tg)
        if best is None or clr < best[0]:
            best = (clr, s, d)
    return best, de, nx, nz


def plume(cfg, curve) -> dict:
    """Зазор от границы струи ускорителя до оперения и диска винта (в плоскости симметрии, консервативно)."""
    a = cfg.aircraft
    tail = [(a.tail_x_m + f * a.tail_chord_m, a.tail_z_m) for f in np.linspace(-0.5, 0.5, 11)]
    best, de, nx, nz = _plume_clear(cfg, curve, tail)
    req = cfg.requirements.min_tail_clearance_m
    out = {"nozzle_exit_d_m": de, "nozzle_x_m": nx, "nozzle_z_m": nz, "half_angle_deg": PLUME_HALF_ANGLE_DEG,
           "required_m": req}
    if best is None:
        out.update({"applicable": False, "ok": True, "note": "оперение не находится за срезом сопла"})
    else:
        out.update({"applicable": True, "clearance_m": best[0], "axial_distance_m": best[1],
                    "axis_distance_m": best[2], "ok": best[0] >= req})
    pd = _prop_disc(cfg)
    if pd:
        bp, *_ = _plume_clear(cfg, curve, pd[1])
        rq = cfg.requirements.min_prop_clearance_m
        out["prop"] = ({"applicable": False, "ok": True, "note": "винт впереди среза сопла"} if bp is None else
                       {"applicable": True, "clearance_m": bp[0], "axial_distance_m": bp[1], "required_m": rq,
                        "ok": bp[0] >= rq})
        # корпус ускорителя и диск винта (геометрическое пересечение)
        m = cfg.motor
        ang = math.radians(m.angle_deg)
        A = np.array([m.x_from_cg_m + 0.5 * m.case_length_m * math.cos(ang), m.z_from_cg_m + 0.5 * m.case_length_m * math.sin(ang)])
        B = np.array([m.x_from_cg_m - 0.5 * m.case_length_m * math.cos(ang), m.z_from_cg_m - 0.5 * m.case_length_m * math.sin(ang)])
        dmin = min(_seg_dist(np.array(p_), A, B) for p_ in pd[1]) - m.case_diameter_m / 2
        out["prop"]["booster_body_clearance_m"] = dmin
        out["prop"]["ok"] = bool(out["prop"]["ok"] and dmin >= rq)
    return out


def propeller(cfg, runs: list[dict]) -> dict | None:
    """Зазоры воздушного винта до направляющей и земли на старте (по историям движения).

    Нижняя точка диска винта в связанных осях (x_винта, z_винта − R); направляющая — линия опор
    (rail_z_m) от задней опоры в начальном положении, длиной rail_length_m.
    """
    pd = _prop_disc(cfg)
    if not pd:
        return None
    eng = pd[0]
    ln, e = cfg.launcher, cfg.engine
    R = e.prop_diameter_m / 2
    gr = math.radians(ln.angle_deg)
    er = np.array([math.cos(gr), math.sin(gr)])
    nr = np.array([-math.sin(gr), math.cos(gr)])
    bx, bz = eng.x, eng.z - R
    rail_min = (float("inf"), None, None)
    ground_min = (float("inf"), None, None)
    for run in runs:
        h = run["history"]
        th0 = math.radians(h["theta"][0])
        c0 = np.array([h["x"][0], h["z"][0]])
        A = c0 + np.array([ln.shoe_rear_m * math.cos(th0) - ln.rail_z_m * math.sin(th0),
                           ln.shoe_rear_m * math.sin(th0) + ln.rail_z_m * math.cos(th0)])
        for i, t in enumerate(h["t"]):
            th = math.radians(h["theta"][i])
            P = np.array([h["x"][i] + bx * math.cos(th) - bz * math.sin(th),
                          h["z"][i] + bx * math.sin(th) + bz * math.cos(th)])
            u = float((P - A) @ er)
            if 0 <= u <= ln.rail_length_m:
                w = float((P - A) @ nr)
                if w < rail_min[0]:
                    rail_min = (w, t, run.get("label"))
            if P[1] < ground_min[0]:
                ground_min = (float(P[1]), t, run.get("label"))
    rq = cfg.requirements.min_prop_clearance_m
    static = eng.z - R - ln.rail_z_m
    return {"placement": e.placement, "diameter_m": e.prop_diameter_m, "x_m": eng.x, "z_m": eng.z,
            "static_rail_clearance_m": static,
            "rail_clearance_m": None if rail_min[1] is None else rail_min[0], "rail_t_s": rail_min[1],
            "rail_case": rail_min[2], "ground_clearance_m": ground_min[0], "ground_t_s": ground_min[1],
            "ground_case": ground_min[2], "required_m": rq,
            "ok": (rail_min[1] is None or rail_min[0] >= rq) and ground_min[0] >= rq}


def jet_zone(cfg, curve) -> dict:
    """Опасная зона струи за пусковой установкой и точка падения струи на грунт."""
    m, ln = cfg.motor, cfg.launcher
    rho = air_density(cfg.environment)
    F = curve["F_max_N"]
    u_safe = cfg.requirements.jet_safe_speed_ms
    L = JET_K * math.sqrt(F / rho) / u_safe
    # направление струи к горизонту в момент старта: угол ПУ + угол установки + наклон ускорителя
    dive = math.radians(ln.angle_deg + ln.mount_incidence_deg + m.angle_deg)
    gr = math.radians(ln.angle_deg)
    h_noz = max(ln.height_m - ln.rail_length_m * math.sin(gr) + m.z_from_cg_m, 0.05)
    x_ground = h_noz / math.tan(dive) if dive > 0.01 else float("inf")
    width = 2 * L * math.tan(math.radians(12.0))
    return {"F_N": F, "count": m.count, "u_safe_ms": u_safe, "length_m": L * math.sqrt(m.count),
            "width_m": width, "jet_down_angle_deg": math.degrees(dive), "nozzle_height_m": h_noz,
            "ground_impingement_m": x_ground,
            "note": "граница по скорости на оси затопленной струи u = 7·√(F/ρ)/x; при наклоне струи к грунту "
                    "возможен рикошет частиц — зону расширяют по местным правилам"}


def separation(cfg, nom: dict, dt: float = 0.002, T: float = 1.0) -> dict | None:
    """Траектория сброшенного корпуса относительно самолёта: минимальный зазор до оперения."""
    rel = nom.get("case_release")
    if not rel or cfg.motor.case_mass_kg <= 0:
        return None
    a, m = cfg.aircraft, cfg.motor
    H = nom["history"]
    t_h = np.asarray(H["t"])
    rho = air_density(cfg.environment)
    A = 0.7 * m.case_diameter_m * m.case_length_m
    k = 0.5 * rho * m.case_cd * A / max(m.case_mass_kg, 1e-3)
    th0 = rel["theta"]
    c, s_ = math.cos(th0), math.sin(th0)
    x = rel["x"] + m.x_from_cg_m * c - m.z_from_cg_m * s_
    z = rel["z"] + m.x_from_cg_m * s_ + m.z_from_cg_m * c
    vx = rel["vx"] + m.separation_speed_ms * s_
    vz = rel["vz"] - m.separation_speed_ms * c
    ang = math.radians(m.angle_deg)
    half = 0.5 * m.case_length_m
    t = rel["t"]
    t_end = min(t + T, float(t_h[-1]))
    best = (float("inf"), 0.0)
    pd = _prop_disc(cfg, 7)
    best_p = (float("inf"), 0.0)
    path = []
    while t < t_end:
        xa = float(np.interp(t, t_h, H["x"]))
        za = float(np.interp(t, t_h, H["z"]))
        th = math.radians(float(np.interp(t, t_h, H["theta"])))
        dx, dz = x - xa, z - za
        xb = dx * math.cos(th) + dz * math.sin(th)
        zb = -dx * math.sin(th) + dz * math.cos(th)
        path.append((t - rel["t"], xb, zb))
        # концы корпуса (ориентация корпуса сохраняется в связанных осях на начальном участке)
        for e in (-half, half):
            ex, ez = xb + e * math.cos(ang), zb + e * math.sin(ang)
            for f in np.linspace(-0.5, 0.5, 5):
                d = math.hypot(ex - (a.tail_x_m + f * a.tail_chord_m), ez - a.tail_z_m) - m.case_diameter_m / 2
                if d < best[0]:
                    best = (d, t - rel["t"])
            if pd:
                for px, pz in pd[1]:
                    d = math.hypot(ex - px, ez - pz) - m.case_diameter_m / 2
                    if d < best_p[0]:
                        best_p = (d, t - rel["t"])
        V = math.hypot(vx + cfg.environment.headwind_ms, vz)
        vx += -k * V * (vx + cfg.environment.headwind_ms) * dt
        vz += (-k * V * vz - G0) * dt
        x += vx * dt
        z += vz * dt
        t += dt
    req = cfg.requirements.min_tail_clearance_m
    rq_p = cfg.requirements.min_prop_clearance_m
    prop = {"min_clearance_m": best_p[0], "t_min_s": best_p[1], "required_m": rq_p, "ok": best_p[0] >= rq_p} \
        if pd else None
    return {"min_clearance_m": best[0], "t_min_s": best[1], "required_m": req, "ok": best[0] >= req, "prop": prop,
            "separation_speed_ms": m.separation_speed_ms,
            "path_body": path[:: max(1, len(path) // 150)]}


def rail_strength(cfg, nom: dict) -> dict | None:
    ln = cfg.launcher
    if not (ln.rail_overhang_m > 0 and ln.rail_EI_Nm2 > 0 and ln.rail_W_m3 > 0):
        return None
    sh = nom["shoe_load_max_N"]
    N = max(sh["front"], sh["rear"])
    Lat = sh.get("lateral", 0.0)
    P = math.hypot(N, Lat)
    L = ln.rail_overhang_m
    M = P * L
    sigma = M / ln.rail_W_m3 / 1e6
    defl = P * L**3 / (3 * ln.rail_EI_Nm2)
    slope = math.degrees(P * L**2 / (2 * ln.rail_EI_Nm2))
    return {"load_N": P, "normal_N": N, "lateral_N": Lat, "overhang_m": L, "moment_Nm": M, "stress_MPa": sigma,
            "allow_MPa": ln.rail_sigma_allow_MPa, "safety_factor": ln.rail_sigma_allow_MPa / sigma if sigma > 0 else float("inf"),
            "deflection_mm": 1000 * defl, "tip_slope_deg": slope,
            "ok": sigma <= ln.rail_sigma_allow_MPa and slope <= 0.5}
