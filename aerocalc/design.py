"""Проектный анализ: constraint-диаграмма T/W–W/S (основное уравнение Маттингли),
расчёт по профилю полёта с определением радиуса/дальности, весовой анализ класса II (Raymer)."""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import isa
from .units import FT, G0, LB

# ====================================================================== CONSTRAINT


def constraint_analysis(ac, aero, perf) -> dict:
    """Потребная стартовая тяговооружённость T_SL/W_TO в зависимости от W_TO/S (Н/м²)."""
    rq = ac.requirements
    op = ac.operations
    eng = perf.engine
    m = ac.mass
    WS_act = m.mtow * G0 / ac.wing.area
    TW_act = eng.static_thrust_sl() / (m.mtow * G0)
    ws = np.linspace(0.3 * WS_act, 1.8 * WS_act, 80)
    beta_c = rq.combat_weight_fraction
    curves = []

    def master(name, h, M, n=1.0, ps=0.0, beta=1.0, setting="max"):
        at = isa(h)
        V = max(M, 0.05) * at.a
        q = 0.5 * at.rho * V**2
        alpha = eng.lapse(V, h, setting)
        if alpha <= 0:
            return
        cd0 = aero.cd0(M, h)
        K = aero.k_factor(mach=M)
        tw = []
        for w in ws:
            CL = n * beta * w / q
            cdw = aero.cd_wave(CL, M) if M > 0.4 else 0.0
            tw.append(beta / alpha * (q / (beta * w) * (cd0 + cdw + K * CL**2) + ps / V))
        curves.append({"name": name, "kind": "tw", "tw": tw})

    # крейсер
    cm = rq.cruise_mach or (op.cruise_mach if op.cruise_mach > 0 else op.cruise_tas_kt * 0.5144 /
                            isa(op.cruise_altitude_m).a)
    ch = rq.cruise_altitude_m or op.cruise_altitude_m
    master(f"Крейсер M{cm:.2f}, H={ch:.0f} м", ch, cm, beta=0.95,
           setting="mil" if ac.propulsion.type == "afterburning" else "max")
    if rq.turn_n > 0:
        master(f"Установившийся вираж n={rq.turn_n:g}, M{rq.turn_mach:g}, H={rq.turn_altitude_m:.0f} м",
               rq.turn_altitude_m, rq.turn_mach, n=rq.turn_n, beta=beta_c)
    if rq.ps_ms > 0:
        master(f"Ps={rq.ps_ms:g} м/с, M{rq.ps_mach:g}, H={rq.ps_altitude_m:.0f} м",
               rq.ps_altitude_m, rq.ps_mach, ps=rq.ps_ms, beta=beta_c)
    if rq.supercruise_mach > 0:
        master(f"Бесфорсажный сверхзвук M{rq.supercruise_mach:g}", rq.supercruise_altitude_m,
               rq.supercruise_mach, beta=beta_c, setting="mil")
    if rq.ceiling_m > 0:
        at = isa(rq.ceiling_m)
        # потолок: Ps = 0.5 м/с на скорости наименьшего сопротивления
        tw = []
        cd0 = aero.cd0(0.6, rq.ceiling_m)
        for w in ws:
            V = math.sqrt(2 * 0.85 * w / at.rho * math.sqrt(aero.K / cd0))
            M = V / at.a
            alpha = eng.lapse(V, rq.ceiling_m, "max")
            q = 0.5 * at.rho * V**2
            CL = 0.85 * w / q
            tw.append(0.85 / alpha * (q / (0.85 * w) * (cd0 + aero.k_factor(mach=M) * CL**2) + 0.5 / V))
        curves.append({"name": f"Практический потолок {rq.ceiling_m:.0f} м", "kind": "tw", "tw": tw})
    if rq.takeoff_ground_roll_m > 0:
        clto = aero.clmax("takeoff")
        rho = isa(op.field_elevation_m).rho
        tw = [1.44 * w / (G0 * rho * clto * rq.takeoff_ground_roll_m) + op.runway_mu for w in ws]
        curves.append({"name": f"Разбег {rq.takeoff_ground_roll_m:.0f} м", "kind": "tw", "tw": tw})
    if rq.landing_ground_roll_m > 0:
        rho = isa(op.field_elevation_m).rho
        vtd = math.sqrt(2 * op.brake_mu * G0 * rq.landing_ground_roll_m)
        vs = vtd / 1.15
        ws_max = 0.5 * rho * vs**2 * aero.clmax("landing") / (m.mlw / m.mtow)
        curves.append({"name": f"Пробег {rq.landing_ground_roll_m:.0f} м", "kind": "ws_max", "ws_max": ws_max})

    # проверка проектной точки
    checks = []
    for c in curves:
        if c["kind"] == "tw":
            req = float(np.interp(WS_act, ws, c["tw"]))
            checks.append({"constraint": c["name"], "required": req, "actual": TW_act,
                           "ok": TW_act >= req, "margin_pct": 100 * (TW_act / req - 1)})
        else:
            checks.append({"constraint": c["name"], "required": c["ws_max"], "actual": WS_act,
                           "ok": WS_act <= c["ws_max"], "margin_pct": 100 * (c["ws_max"] / WS_act - 1),
                           "units": "W/S, Н/м²"})
    env = np.max([c["tw"] for c in curves if c["kind"] == "tw"], axis=0) if curves else np.zeros_like(ws)
    ws_lim = min([c["ws_max"] for c in curves if c["kind"] == "ws_max"], default=ws[-1])
    feas = ws <= ws_lim
    k = int(np.argmin(np.where(feas, env, np.inf)))
    return {"ws_Nm2": ws.tolist(), "curves": curves, "design_point": {"ws": WS_act, "tw": TW_act},
            "checks": checks, "all_ok": all(c["ok"] for c in checks),
            "optimum": {"ws": float(ws[k]), "tw": float(env[k])}, "envelope_tw": env.tolist()}


# ====================================================================== MISSION

def _climb_fraction(M):
    return 1.0065 - 0.0325 * M if M < 1 else 0.991 - 0.007 * M - 0.01 * M**2


def _fly(ac, perf, segs, X, payload):
    """Прогон профиля при неизвестной дистанции X (км) для сегментов 'radius'/'range'."""
    op = ac.operations
    m = ac.mass
    fuel0 = min(m.max_fuel, m.mtow - m.oew - payload)
    mass = m.oew + payload + fuel0
    rows, total_d, total_t = [], 0.0, 0.0
    h_cur = 0.0
    floor = 0.6 * m.oew
    cm_def = op.cruise_mach if op.cruise_mach > 0 else None
    for sg in segs:
        t = sg["type"]
        m_start = mass
        d = tt = 0.0
        if t == "warmup_takeoff":
            mass *= 0.97 if ac.propulsion.type != "propeller" else 0.985
            tt = 600
        elif t == "climb":
            h_to = sg.get("altitude_m", op.cruise_altitude_m)
            M = sg.get("mach", cm_def or 0.3)
            mass *= _climb_fraction(M) if ac.propulsion.type != "propeller" else 0.99
            tt = max(h_to - h_cur, 0) / 15.0 if ac.propulsion.type != "afterburning" else max(h_to - h_cur, 0) / 60
            h_cur = h_to
        elif t == "cruise":
            h = sg.get("altitude_m", op.cruise_altitude_m)
            M = sg.get("mach", cm_def)
            V = M * isa(h).a if M else op.cruise_tas_kt * 0.514444
            dist = X if sg.get("distance_km") in ("radius", "range") else float(sg.get("distance_km", 0))
            dist_m = dist * 1e3
            steps = 60
            dx = dist_m / steps
            for _ in range(steps):
                if mass < floor:
                    return rows, float("inf"), fuel0, 0.0, 0.0
                D, _ = perf.drag(V, h, mass)
                mass -= perf.fuel_flow(D, V, h) * dx / V
            d, tt = dist, dist_m / V if V else 0
            h_cur = h
        elif t in ("loiter", "reserve") and mass < floor:
            return rows, float("inf"), fuel0, 0.0, 0.0
        elif t == "loiter":
            h = sg.get("altitude_m", h_cur or op.cruise_altitude_m)
            V = max(perf.v_min_drag(mass, h), 1.2 * perf.v_stall(mass, h))
            if ac.propulsion.type == "propeller":
                V = max(V / 3**0.25, 1.2 * perf.v_stall(mass, h))
            tt = sg.get("minutes", 20) * 60
            for _ in range(30):
                D, _ = perf.drag(V, h, mass)
                mass -= perf.fuel_flow(D, V, h) * tt / 30
        elif t == "combat":
            h = sg.get("altitude_m", h_cur)
            V = sg.get("mach", 0.9) * isa(h).a
            tt = sg.get("minutes", 2) * 60
            mass -= perf.engine.fuel_flow_setting(V, h, sg.get("setting", "max")) * tt
            h_cur = h
        elif t == "drop":
            mass -= sg.get("mass_kg", 0)
        elif t == "descent":
            mass *= 0.99
            tt = 900
            h_cur = 0.0
        elif t == "landing":
            mass *= 0.995
            tt = 300
        elif t == "reserve":
            h = 1500.0
            V = max(perf.v_min_drag(mass, h), 1.2 * perf.v_stall(mass, h))
            tt = sg.get("minutes", 30) * 60
            for _ in range(20):
                D, _ = perf.drag(V, h, mass)
                mass -= perf.fuel_flow(D, V, h) * tt / 20
        else:
            raise ValueError(f"Неизвестный тип сегмента профиля: {t}")
        total_d += d
        total_t += tt
        rows.append({"segment": t, "mass_start_kg": m_start, "fuel_kg": m_start - mass
                     + (sg.get("mass_kg", 0) if t == "drop" else 0),
                     "distance_km": d, "time_min": tt / 60, "mass_end_kg": mass})
    fuel_used = m.oew + payload + fuel0 - mass - sum(s.get("mass_kg", 0) for s in segs if s["type"] == "drop")
    return rows, fuel_used, fuel0, total_d, total_t


def mission_analysis(ac, perf) -> dict:
    ms = ac.mission
    m = ac.mass
    payload = m.max_payload if ms.payload_kg < 0 else ms.payload_kg
    segs = ms.segments
    unknown = [s for s in segs if s.get("distance_km") in ("radius", "range")]
    kind = unknown[0]["distance_km"] if unknown else None
    if unknown:
        lo, hi = 0.0, 30000.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            _, used, fuel0, *_ = _fly(ac, perf, segs, mid, payload)
            if used > fuel0:
                hi = mid
            else:
                lo = mid
        X = lo
    else:
        X = 0.0
    rows, used, fuel0, dist, tt = _fly(ac, perf, segs, X, payload)
    return {"name": ms.name, "payload_kg": payload, "fuel_loaded_kg": fuel0, "fuel_used_kg": used,
            "tow_kg": m.oew + payload + fuel0, "result_kind": kind, "result_km": X,
            "total_distance_km": dist, "block_time_h": tt / 3600, "segments": rows,
            "feasible": used <= fuel0 + 1e-6}


# ====================================================================== WEIGHTS (Raymer, класс II)

def weight_analysis(ac, aero, n_ult: float, perf, vd_kt: float = 0.0) -> dict:
    """Статистические массы агрегатов (Raymer, Aircraft Design, гл. 15). Расчёт в фунтах/футах."""
    w = ac.weights
    method = w.method
    if method == "auto":
        method = {"MIL": "fighter", "CS-25": "transport"}.get(ac.operations.certification, "general")
    ft2 = 1 / FT**2
    Wdg = ac.mass.mtow / LB
    Nz = n_ult
    Sw = ac.wing.area * ft2
    A = aero.AR
    tc = ac.wing.thickness_ratio
    lam = ac.wing.taper
    cosL = math.cos(aero.sweep_c4)
    Sht = ac.htail.area * ft2
    Svt = ac.vtail.area * ft2
    L = ac.fuselage.length / FT
    D = ac.fuselage.diameter / FT
    Lt = ac.htail.arm / FT
    Nen = ac.propulsion.engines
    Wl = ac.mass.mlw / LB
    Nl = 1.5 * 3.0
    Lm = w.gear_length_m / FT
    Vt = ac.mass.max_fuel / 0.8 / 3.785                     # галлоны
    Wuav = w.avionics_mass_kg / LB
    M = max(ac.operations.mmo, ac.operations.cruise_mach, 0.3)
    p = ac.propulsion
    if w.engine_dry_mass_kg > 0:
        Wen = w.engine_dry_mass_kg / LB
    elif p.type == "propeller":
        Wen = 1.3 * p.power_kW / LB
    else:
        Wen = 0.17 * p.thrust_static_N / G0 / LB * (1.0 if p.type == "turbofan" else 0.85)
    Swet_fus = aero.wetted_areas()["fuselage"] * ft2
    at_cr = isa(ac.operations.cruise_altitude_m)
    v_cr = (ac.operations.cruise_mach * at_cr.a if ac.operations.cruise_mach
            else ac.operations.cruise_tas_kt * 0.514444)
    q_cr = 0.5 * at_cr.rho * v_cr**2 * 0.0208854                  # Па → фунт/фут²
    c = {}
    if method == "fighter":
        Kvs = 1.19 if w.variable_sweep else 1.0
        Scsw = 0.15 * Sw
        c["wing"] = 0.0103 * Kvs * (Wdg * Nz) ** 0.5 * Sw**0.622 * A**0.785 * tc**-0.4 * (1 + lam) ** 0.05 \
            * cosL**-1.0 * Scsw**0.04
        c["htail"] = 3.316 * (1 + D / (ac.htail.area**0.5 * 2.5 / FT)) ** -2.0 * (Wdg * Nz / 1000) ** 0.260 * Sht**0.806
        Avt = ac.vtail.aspect_ratio
        c["vtail"] = 0.452 * (Wdg * Nz) ** 0.488 * Svt**0.718 * M**0.341 * (ac.vtail.arm / FT) ** -1.0 \
            * (1.2) ** 0.348 * Avt**0.223 * 1.25**0.25 * math.cos(math.radians(ac.vtail.sweep_c4_deg)) ** -0.323
        c["fuselage"] = 0.499 * Wdg**0.35 * Nz**0.25 * L**0.5 * D**0.849 * D**0.685
        c["main_gear"] = (Wl * Nl) ** 0.25 * (Lm * 12) ** 0.973          # длина стойки в дюймах
        c["nose_gear"] = (Wl * Nl) ** 0.290 * (0.8 * Lm * 12) ** 0.5
        c["engine_installed"] = Nen * Wen * 1.0 + 0.013 * Nen**0.795 * (p.thrust_static_N / 4.448) ** 0.579 * Nz \
            + 0.01 * Wen**0.717 * Nen * Nz + 3.5 * 3.0 * 8.0 * Nen
        c["fuel_system"] = 7.45 * Vt**0.47 * w.fuel_tanks**0.066 * Nen**0.052 * \
            (p.thrust_static_N / 4.448 * 1.6 / 1000) ** 0.249
        c["flight_controls"] = 36.28 * M**0.003 * (0.25 * Sw) ** 0.489 * 3**0.484 * w.crew**0.127
        c["instruments"] = 8.0 + 36.37 * Nen**0.676 * w.fuel_tanks**0.237 + 26.4 * (1 + w.crew) ** 1.356
        c["hydraulics"] = 37.23 * 1.0 * 7**0.664
        c["electrical"] = 172.2 * 1.0 * 60**0.152 * w.crew**0.10 * 25**0.10 * Nen**0.091
        c["avionics"] = 2.117 * Wuav**0.933
        c["furnishings"] = 217.6 * w.crew
        c["air_conditioning"] = 201.6 * ((Wuav + 200 * w.crew) / 1000) ** 0.735
    elif method == "transport":
        Scsw = 0.15 * Sw
        c["wing"] = 0.0051 * (Wdg * Nz) ** 0.557 * Sw**0.649 * A**0.5 * tc**-0.4 * (1 + lam) ** 0.1 \
            * cosL**-1 * Scsw**0.1
        Kuht = 1.0
        c["htail"] = 0.0379 * Kuht * Wdg**0.639 * Nz**0.10 * Sht**0.75 * Lt**-1 * (0.3 * Lt) ** 0.704 \
            * math.cos(math.radians(ac.htail.sweep_c4_deg)) ** -1 * ac.htail.aspect_ratio**0.166 * 1.3**0.1
        Ht_Hv = 1.0 if ac.fuselage.tail_type.upper() == "T" else 0.0
        Lv = ac.vtail.arm / FT
        c["vtail"] = 0.0026 * (1 + Ht_Hv) ** 0.225 * Wdg**0.556 * Nz**0.536 * Lv**-0.5 * Svt**0.5 * Lv**0.875 \
            * math.cos(math.radians(ac.vtail.sweep_c4_deg)) ** -1 * ac.vtail.aspect_ratio**0.35 \
            * ac.vtail.thickness_ratio**-0.5
        c["fuselage"] = 0.3280 * 1.06 * 1.0 * (Wdg * Nz) ** 0.5 * L**0.25 * Swet_fus**0.302 * (1 + 0.05) ** 0.04 \
            * (L / D) ** 0.10
        Vs = perf.v_stall(ac.mass.mlw, 0, "landing") / FT
        c["main_gear"] = 0.0106 * Wl**0.888 * Nl**0.25 * (Lm * 12) ** 0.4 * 4**0.321 * 2**-0.5 * Vs**0.1
        c["nose_gear"] = 0.032 * Wl**0.646 * Nl**0.2 * (Lm * 12 * 0.9) ** 0.5 * 2**0.45
        Wec = 2.331 * Wen**0.901 * 1.18
        n = ac.nacelles
        Sn = (n.count * math.pi * n.diameter * n.length * ft2) if n.count else 1.0
        c["nacelles"] = 0.6724 * (n.length / FT if n.count else 5.0) ** 0.10 * (n.diameter / FT if n.count else 3.0) ** 0.294 \
            * Nz**0.119 * Wec**0.611 * Nen**0.984 * Sn**0.224 if n.count else 0.0
        c["engine_installed"] = Nen * Wec
        c["fuel_system"] = 2.405 * Vt**0.606 * 0.5 * w.fuel_tanks**0.5
        c["flight_controls"] = 145.9 * 4**0.554 * 0.5 * (0.2 * Sw) ** 0.20 * 1.0
        c["instruments"] = 4.509 * w.crew**0.541 * Nen * (L + ac.wing.span / FT) ** 0.5
        c["hydraulics"] = 0.2673 * 4 * (L + ac.wing.span / FT) ** 0.937
        c["electrical"] = 7.291 * 40**0.782 * (L * 1.5) ** 0.346 * Nen**0.10
        c["avionics"] = 1.73 * Wuav**0.983
        c["furnishings"] = 0.0577 * w.crew**0.1 * (40 * ac.mass.seats) ** 0.393 * Swet_fus**0.75
        c["air_conditioning"] = 62.36 * (ac.mass.seats + w.crew) ** 0.25 * \
            (math.pi / 4 * D**2 * L * 0.6 / 1000) ** 0.604 * Wuav**0.10
        c["anti_ice"] = 0.002 * Wdg
    else:   # general aviation
        Wfw = ac.mass.max_fuel / LB
        q = max(q_cr, 20.0)
        c["wing"] = 0.036 * Sw**0.758 * Wfw**0.0035 * (A / cosL**2) ** 0.6 * q**0.006 * lam**0.04 \
            * (100 * tc / cosL) ** -0.3 * (Nz * Wdg) ** 0.49
        c["htail"] = 0.016 * (Nz * Wdg) ** 0.414 * q**0.168 * Sht**0.896 * (100 * ac.htail.thickness_ratio) ** -0.12 \
            * ac.htail.aspect_ratio**0.043 * 0.7**-0.02
        c["vtail"] = 0.073 * (Nz * Wdg) ** 0.376 * q**0.122 * Svt**0.873 * \
            (100 * ac.vtail.thickness_ratio / math.cos(math.radians(ac.vtail.sweep_c4_deg))) ** -0.49 \
            * (ac.vtail.aspect_ratio / math.cos(math.radians(ac.vtail.sweep_c4_deg)) ** 2) ** 0.357 * 0.6**0.039
        c["fuselage"] = 0.052 * Swet_fus**1.086 * (Nz * Wdg) ** 0.177 * Lt**-0.051 * (L / D) ** -0.072 * q**0.241
        c["main_gear"] = 0.095 * (Nl * Wl) ** 0.768 * (Lm) ** 0.409
        c["nose_gear"] = 0.125 * (Nl * Wl) ** 0.566 * (0.8 * Lm) ** 0.845
        c["engine_installed"] = 2.575 * Wen**0.922 * Nen
        c["fuel_system"] = 2.49 * Vt**0.726 * 0.5**0.363 * w.fuel_tanks**0.242 * Nen**0.157
        c["flight_controls"] = 0.053 * L**1.536 * (ac.wing.span / FT) ** 0.371 * (Nz * Wdg * 1e-4) ** 0.80
        c["hydraulics"] = 0.001 * Wdg
        c["avionics"] = 2.117 * Wuav**0.933
        c["electrical"] = 12.57 * (c["fuel_system"] + c["avionics"]) ** 0.51
        c["furnishings"] = max(0.0582 * Wdg - 65, 0)
    comp = {k: v * LB for k, v in c.items()}
    if ac.fuselage.tail_type == "twin_boom":          # хвостовые балки (проектировочный расчёт трубы)
        from .tail_arm import boom_sizing
        vd = vd_kt if vd_kt > 0 else 1.4 * ac.operations.vmo_kt
        comp["tail_booms"] = boom_sizing(ac, aero.pf, vd, n_ult / 1.5)["mass_total_kg"]
    total = sum(comp.values())
    return {"method": method, "n_ultimate": n_ult, "components_kg": comp, "empty_mass_estimate_kg": total,
            "oew_input_kg": ac.mass.oew, "difference_pct": 100 * (total / ac.mass.oew - 1),
            "structure_kg": sum(comp.get(k, 0) for k in ("wing", "htail", "vtail", "fuselage", "main_gear",
                                                         "nose_gear", "nacelles", "tail_booms")),
            "wing_mass_input_kg": ac.structure.wing_mass}
