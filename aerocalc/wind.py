"""Влияние ветра, порывов и атмосферной турбулентности (в первую очередь для лёгких самолётов и БЛА).

* Дискретный порыв 1−cos (CS-23.341 / CS-25.341): вертикальный — перегрузка, α, θ, высота во времени;
  сравнение пика с формулой Пратта; влияние длины порыва.
* Боковой порыв 1−cos: скольжение, крен, рыскание, боковая перегрузка, нагрузка на ВО.
* Сдвиг ветра на заходе (потеря встречного ветра + нисходящий поток): скорость, высота.
* Непрерывная турбулентность (модель Драйдена, MIL-F-8785C): слабая / умеренная / сильная —
  СКО и пики перегрузки, крена, тангажа, скорости.
* Боковой ветер на посадке: угол сноса, скольжение «крылом вниз» — потребные элероны, руль направления,
  крен; предельный боковой ветер по органам управления; требование CS-23.233 (0.2·VS0).
* Стоянка в ветер: скорость ветра, при которой самолёт «взлетает» на стоянке и опрокидывается вбок;
  рекомендация по швартовке.
* Взлётная и посадочная дистанции во встречный и попутный ветер; дальность в ветер.

Модели линейные (малые отклонения от установившегося полёта). Дискретные порывы и сдвиг ветра — рули
зажаты (реакция «без пилота»); турбулентность — с простой моделью пилота (удержание тангажа и крена).
Нестационарный подъём при входе в порыв — функция Кюсснера. Порыв замороженный (гипотеза Тейлора). Временные ряды используются в 3D-анимации просмотрщика.
"""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import RHO0, isa
from .dynamics import FlightDynamics
from .loads import gust_factor
from .units import FT, G0, KT

INTENSITY = {"слабая": 15.0, "умеренная": 30.0, "сильная": 45.0}       # W20, уз (MIL-F-8785C)
HIGH_ALT_SIGMA = {"слабая": 1.5, "умеренная": 3.0, "сильная": 6.0}       # σ, м/с на средних высотах


def _rk4(A, Bs, inputs, t):
    """x' = A x + Σ B_k·u_k(t); inputs — массивы u_k на сетке t (линейная интерполяция внутри шага)."""
    n = A.shape[0]
    x = np.zeros(n)
    X = np.zeros((len(t), n))
    U = np.array(inputs) if len(inputs) else np.zeros((0, len(t)))
    B = np.array(Bs).T if len(Bs) else np.zeros((n, 0))
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        u0, u1 = U[:, i], U[:, i + 1]
        um = 0.5 * (u0 + u1)
        k1 = A @ x + B @ u0
        k2 = A @ (x + dt / 2 * k1) + B @ um
        k3 = A @ (x + dt / 2 * k2) + B @ um
        k4 = A @ (x + dt * k3) + B @ u1
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[i + 1] = x
    return X


def kussner(t, wg, V, c):
    """Нестационарный подъём при входе в порыв: эффективный порыв = ∫ψ(t−τ)·dwg(τ), ψ — функция Кюсснера."""
    t = np.asarray(t)
    dt = t[1] - t[0]
    sc = 2 * V * (t - t[0]) / c
    psi = 1 - 0.5 * np.exp(-0.13 * sc) - 0.5 * np.exp(-sc)
    dw = np.diff(np.asarray(wg), prepend=wg[0])
    return np.convolve(dw, psi)[: len(t)] if dt > 0 else np.asarray(wg)


def one_minus_cos(t, V, H, U):
    """Порыв 1−cos длиной 2H (м), максимум U, вход в порыв при t = 0.5 с."""
    x = V * (np.asarray(t) - 0.5)
    return np.where((x >= 0) & (x <= 2 * H), U / 2 * (1 - np.cos(np.pi * x / H)), 0.0)


class WindModel:
    """Линейная модель самолёта в возмущённой атмосфере для одного режима полёта."""

    def __init__(self, ac, aero, stab, h, V_tas, mass, config="clean", pilot=False):
        self.ac, self.aero = ac, aero
        self.fd = FlightDynamics(ac, aero, stab)
        at = isa(h)
        self.h, self.V, self.mass, self.config = h, V_tas, mass, config
        self.d = self.fd.derivatives(h, V_tas / at.a, mass, config)
        self.m = self.fd.matrices(self.d)
        A = self.m["A_lon"]
        self.Zu, self.Zw = A[1, 0], A[1, 1]
        self.c = aero.pf.mac
        # момент от порыва на ГО (входит в порыв позже крыла на lt/V)
        d = self.d
        Iy = self.m["inertia"][1]
        self.M_tail = -stab["tail_lift_slope"] * ac.htail.efficiency * stab["VH"] * d["q"] * ac.wing.area * self.c \
            / (V_tas * Iy)
        self.tau_tail = ac.htail.arm / V_tas
        self.pilot = pilot
        if pilot:                                       # пилот/автопилот: удержание тангажа и крена
            self.A_lon = _hold(A, self.m["B_lon"], 3, 2, 1.0, 0.3)
            self.A_lat = _hold(self.m["A_lat"], self.m["B_ail"], 3, 1, 1.5, 0.3)
        else:
            self.A_lon, self.A_lat = A, self.m["A_lat"]

    # --------------------------------------------------------- продольное: ug — по полёту (+ попутный), wg — вверх
    def longitudinal(self, t, ug, wg):
        A0 = self.m["A_lon"]
        Bu, Bw = -A0[:, 0], A0[:, 1].copy()             # аэродинамика зависит от (u − ug), (w + wg_вверх)
        Bw[2] -= self.M_tail
        Bt = np.array([0.0, 0.0, self.M_tail, 0.0])
        wg_eff = kussner(t, wg, self.V, self.c)
        wg_tail = np.interp(np.asarray(t) - self.tau_tail, t, wg_eff, left=0.0)
        X = _rk4(self.A_lon, [Bu, Bw, Bt], [ug, wg_eff, wg_tail], t)
        u, w, q, th = X.T
        u_rel, w_rel = u - ug, w + wg_eff
        dn = -(self.Zu * u_rel + self.Zw * w_rel) / G0
        hdot = self.V * th - w
        dh = np.concatenate([[0.0], np.cumsum(0.5 * (hdot[1:] + hdot[:-1]) * np.diff(t))])
        return {"t": t, "dn": dn, "alpha_deg": np.degrees(w_rel / self.V), "theta_deg": np.degrees(th),
                "q_deg_s": np.degrees(q), "dV_air_ms": u_rel, "dh_m": dh, "ug": ug, "wg": wg}

    # --------------------------------------------------------- боковое: vg — боковой порыв (+ справа налево → β < 0)
    def lateral(self, t, vg):
        Bv = -self.m["A_lat"][:, 0] / self.V
        X = _rk4(self.A_lat, [Bv], [vg], t)
        beta, p, r, phi = X.T
        beta_rel = beta - vg / self.V
        q = self.d["q"]
        ny = q * self.ac.wing.area * self.d["CYb"] * beta_rel / (self.mass * G0)
        psi = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])
        ydot = self.V * (beta + psi)
        y = np.concatenate([[0.0], np.cumsum(0.5 * (ydot[1:] + ydot[:-1]) * np.diff(t))])
        vt = self.ac.vtail
        av = self.d["av"]
        F_vt = q * vt.area * av * 0.95 * np.abs(beta_rel)
        return {"t": t, "beta_deg": np.degrees(beta_rel), "phi_deg": np.degrees(phi), "psi_deg": np.degrees(psi),
                "p_deg_s": np.degrees(p), "r_deg_s": np.degrees(r), "ny": ny, "dy_m": y, "vg": vg,
                "vtail_load_N": F_vt}


def _hold(A, B, i_ang, i_rate, k_ang, k_rate):
    """Замкнутая система с простым регулятором δ = ±(k·угол + k·скорость); знак — устойчивый вариант."""
    best = None
    for sg in (1.0, -1.0):
        K = np.zeros(A.shape[0])
        K[i_ang], K[i_rate] = sg * k_ang, sg * k_rate
        Ac = A + np.outer(B, K)
        r = np.linalg.eigvals(Ac).real.max()
        if best is None or r < best[0]:
            best = (r, Ac)
    return best[1]


# ------------------------------------------------------------------ турбулентность Драйдена

def dryden_params(h, intensity):
    """Масштабы L (м) и СКО σ (м/с) для u, v, w по MIL-F-8785C."""
    hf = max(h / FT, 10.0)
    if hf < 1000:
        w20 = INTENSITY[intensity] * KT
        sw = 0.1 * w20
        k = (0.177 + 0.000823 * hf)
        Lw, Lu = hf / 2 * FT, hf / k**1.2 * FT
        su = sw / k**0.4
        return {"Lu": Lu, "Lv": Lu, "Lw": Lw, "su": su, "sv": su, "sw": sw}
    s = HIGH_ALT_SIGMA[intensity]
    L = 1750 * FT
    return {"Lu": L, "Lv": L, "Lw": L, "su": s, "sv": s, "sw": s}


def dryden_series(t, V, p, seed=1):
    """Реализации ug, vg, wg (фильтры Драйдена, белый шум); замороженная турбулентность."""
    rng = np.random.default_rng(seed)
    dt = t[1] - t[0]
    n = len(t)
    out = {}
    # u: первый порядок
    Lu, su = p["Lu"], p["su"]
    a = math.exp(-V * dt / Lu)
    e = rng.standard_normal(n)
    u = np.zeros(n)
    for i in range(1, n):
        u[i] = a * u[i - 1] + su * math.sqrt(1 - a * a) * e[i]
    out["ug"] = u
    # v, w: второй порядок, H(s) = σ√(L/πV)·(1 + √3 L/V s)/(1 + L/V s)²
    for key, L, s in (("vg", p["Lv"], p["sv"]), ("wg", p["Lw"], p["sw"])):
        tau = L / V
        A = np.array([[0.0, 1.0], [-1 / tau**2, -2 / tau]])
        B = np.array([0.0, 1 / tau**2])
        C = np.array([1.0, math.sqrt(3) * tau])
        # белый шум единичной спектральной плотности → дискретный с дисперсией 1/dt
        wn = rng.standard_normal(n) / math.sqrt(dt)
        x = np.zeros(2)
        y = np.zeros(n)
        Ad = np.eye(2) + A * dt + A @ A * dt * dt / 2
        for i in range(1, n):
            x = Ad @ x + B * wn[i] * dt
            y[i] = C @ x
        sd = y[n // 10:].std()
        out[key] = y * (s / sd if sd > 0 else 0.0)
    return out


# ------------------------------------------------------------------ установившееся скольжение (боковой ветер)

def crosswind_trim(d, beta):
    """Прямолинейный полёт со скольжением β: δэ, δн, крен φ (рад). Y: CYββ + CYδн δн + CL·φ = 0."""
    A = np.array([[0.0, d["CYdr"], d["CL"]],
                  [d["Clda"], d["Cldr"], 0.0],
                  [d["Cnda"], d["Cndr"], 0.0]])
    rhs = -np.array([d["CYb"], d["Clb"], d["Cnb"]]) * beta
    da, dr, phi = np.linalg.solve(A, rhs)
    return da, dr, phi


def crosswind_analysis(ac, d, V):
    ct = ac.controls
    rows = []
    lim = None
    for vcw in np.arange(0.0, 20.01, 1.0):
        beta = math.asin(min(vcw / V, 0.9))
        da, dr, phi = crosswind_trim(d, beta)
        r = {"crosswind_ms": float(vcw), "crab_deg": math.degrees(beta), "beta_deg": math.degrees(beta),
             "aileron_deg": math.degrees(abs(da)), "rudder_deg": math.degrees(abs(dr)),
             "bank_deg": math.degrees(abs(phi))}
        r["ok"] = r["rudder_deg"] <= ct.max_rudder_deg and r["aileron_deg"] <= ct.max_aileron_deg \
            and r["bank_deg"] <= 10.0
        rows.append(r)
        if lim is None and not r["ok"]:
            lim = (vcw, "руль направления" if r["rudder_deg"] > ct.max_rudder_deg else
                   "элероны" if r["aileron_deg"] > ct.max_aileron_deg else "крен > 10°")
    # точный предел по линейной интерполяции
    limit = 20.0
    reason = "не достигнут до 20 м/с"
    if lim is not None:
        k = int(lim[0])
        a, b = rows[k - 1], rows[k]
        f = []
        for key, mx in (("rudder_deg", ct.max_rudder_deg), ("aileron_deg", ct.max_aileron_deg), ("bank_deg", 10.0)):
            if b[key] > mx and b[key] > a[key]:
                f.append(a["crosswind_ms"] + (mx - a[key]) / (b[key] - a[key]))
        limit = min(f) if f else float(lim[0])
        reason = lim[1]
    return {"rows": rows, "limit_ms": limit, "limit_reason": reason}


# ------------------------------------------------------------------ стоянка в ветер

def parked_wind(ac, aero, ground):
    W = ac.mass.mtow * G0
    oew = ac.mass.oew * G0
    S = ac.wing.area
    a = aero.cl_alpha(0.1)
    att = 0.0 if ac.gear.type != "taildragger" else 11.0
    cl_g = max(a * (math.radians(ac.wing.incidence_deg + att) - aero.alpha0["clean"]), 0.05)
    v_lift = math.sqrt(2 * oew / (RHO0 * S * cl_g))                       # пустой самолёт — худший случай
    f = ac.fuselage
    H = (ground or {}).get("axis_height_m") or (ac.weights.gear_length_m + f.diameter / 2)
    track = (ground or {}).get("track_m") or min(0.25 * ac.wing.span, 3 * f.diameter)
    vt = ac.vtail
    hv = math.sqrt(vt.area * vt.aspect_ratio)
    A_side = 0.75 * f.length * f.diameter + vt.area
    z_c = (0.75 * f.length * f.diameter * H + vt.area * (H + f.diameter / 2 + hv / 2)) / A_side
    # опрокидывание вбок: боковая сила (Cy ≈ 1.2) + подъёмная сила наветренной консоли (крен от ветра)
    cl_roll = 0.08                                                         # Cl от бокового ветра при β = 90° (оценка)

    def overturn_moment(V):
        q = 0.5 * RHO0 * V**2
        return q * A_side * 1.2 * z_c + q * S * ac.wing.span * cl_roll

    V = 1.0
    while overturn_moment(V) < oew * track / 2 and V < 80:
        V += 0.1
    v_tip = V
    v_tie = 0.5 * min(v_lift, v_tip)
    return {"ground_attitude_deg": att, "CL_ground": cl_g, "wind_lift_empty_ms": v_lift,
            "wind_lift_mtow_ms": math.sqrt(2 * W / (RHO0 * S * cl_g)),
            "wind_overturn_ms": v_tip, "side_area_m2": A_side, "tie_down_above_ms": v_tie,
            "note": "Пустой самолёт, ветер спереди (подъём) и сбоку (опрокидывание); порывы до 1.5× средней скорости "
                    "— швартуйте при среднем ветре выше указанного."}


# ------------------------------------------------------------------ сводный расчёт

def _series(r, keys, step=1):
    return {k: np.asarray(r[k])[::step].round(5).tolist() for k in keys}


def wind_analysis(ac, aero, perf, stab, vn=None, ground=None, seed=7) -> dict:
    op, m = ac.operations, ac.mass
    cert = op.certification
    out = {"warnings": [], "animations": []}
    c = aero.pf.mac
    # ---------- вертикальный порыв на VB/VC/VD (CS-23/25, у земли, MTOW)
    h0 = 0.0
    vc_eas = (vn["speeds_kt"]["VC"] if vn else op.vmo_kt) * KT
    vd_eas = (vn["speeds_kt"]["VD"] if vn else 1.4 * op.vmo_kt) * KT
    vb_eas = (vn["speeds_kt"].get("VB") if vn and vn["speeds_kt"].get("VB") else 0.8 * op.vmo_kt / KT * KT)
    vb_eas = vb_eas * KT if vn and vn["speeds_kt"].get("VB") else 0.8 * vc_eas
    mu, kg, a_g, ws = gust_factor(ac, aero, h0)
    H_reg = 12.5 * c if cert != "CS-25" else 350 * FT
    gust_rows = []
    T = np.arange(0.0, 6.0001, 0.01)
    for name, Veas, ude in (("VB", vb_eas, 66 * FT), ("VC", vc_eas, 50 * FT), ("VD", vd_eas, 25 * FT)):
        wm = WindModel(ac, aero, stab, h0, Veas, m.mtow)
        wg = one_minus_cos(T, Veas, H_reg, ude)
        r = wm.longitudinal(T, np.zeros_like(T), wg)
        pratt = kg * RHO0 * ude * Veas * a_g / (2 * ws)
        gust_rows.append({"speed": name, "V_kt": Veas / KT, "Ude_ms": ude, "H_m": H_reg,
                          "dn_peak": float(r["dn"].max()), "dn_pratt": pratt,
                          "ratio": float(r["dn"].max() / pratt) if pratt else None,
                          "alpha_peak_deg": float(r["alpha_deg"].max()),
                          "theta_peak_deg": float(np.abs(r["theta_deg"]).max()),
                          "dh_max_m": float(r["dh_m"].max())})
        if name == "VC":
            vc_model, vc_series = wm, r
    out["vertical_gust"] = {"H_reg_m": H_reg, "mu_g": mu, "K_g": kg, "rows": gust_rows}
    # влияние длины порыва (на VC)
    hs = []
    for H in np.unique(np.round(np.concatenate([[H_reg], np.geomspace(3 * c, 300.0, 14)]), 2)):
        TT = np.arange(0.0, max(6.0, 2 * H / vc_eas + 4), 0.01)
        r = vc_model.longitudinal(TT, np.zeros_like(TT), one_minus_cos(TT, vc_eas, H, 50 * FT))
        hs.append({"H_m": float(H), "dn_peak": float(r["dn"].max()), "theta_peak_deg": float(np.abs(r["theta_deg"]).max()),
                   "dh_max_m": float(r["dh_m"].max())})
    out["vertical_gust"]["tuning"] = hs
    worst = max(hs, key=lambda x: x["dn_peak"])
    out["vertical_gust"]["worst_H_m"] = worst["H_m"]
    out["vertical_gust"]["worst_dn"] = worst["dn_peak"]
    st = 2
    out["vertical_gust"]["series_VC"] = _series(vc_series, ("t", "dn", "alpha_deg", "theta_deg", "dh_m", "wg"), st)
    out["animations"].append(_anim("Вертикальный порыв на VC (CS, 1−cos)", vc_model, T, vc_series, None, st))

    # ---------- боковой порыв на VC
    vg = one_minus_cos(T, vc_eas, H_reg, 50 * FT)
    rl = vc_model.lateral(T, vg)
    out["lateral_gust"] = {"V_kt": vc_eas / KT, "U_ms": 50 * FT, "H_m": H_reg,
                           "beta_peak_deg": float(np.abs(rl["beta_deg"]).max()),
                           "phi_peak_deg": float(np.abs(rl["phi_deg"]).max()),
                           "psi_final_deg": float(rl["psi_deg"][-1]),
                           "ny_peak": float(np.abs(rl["ny"]).max()),
                           "vtail_load_peak_N": float(rl["vtail_load_N"].max()),
                           "series": _series(rl, ("t", "beta_deg", "phi_deg", "psi_deg", "ny", "vg"), st)}
    out["animations"].append(_anim("Боковой порыв на VC (1−cos)", vc_model, T, None, rl, st))

    # ---------- заход на посадку
    vs0 = math.sqrt(2 * m.mlw * G0 / (RHO0 * ac.wing.area * aero.clmax("landing")))
    v_app = 1.3 * vs0
    h_app = 150.0
    app = WindModel(ac, aero, stab, h_app, v_app, m.mlw, "landing")
    # сдвиг ветра: потеря 10 м/с встречного ветра за 5 с + нисходящий поток 3 м/с
    T2 = np.arange(0.0, 40.0001, 0.02)
    dU, Wd, t1, t2 = 10.0, 3.0, 2.0, 7.0
    ramp = np.clip((T2 - t1) / (t2 - t1), 0, 1)
    ug = dU * 0.5 * (1 - np.cos(np.pi * ramp))                   # встречный ветер пропадает → как попутный порыв
    wgd = -Wd * np.where((T2 > t1) & (T2 < t2 + 8), np.sin(np.pi * np.clip((T2 - t1) / 15, 0, 1)), 0.0)
    rs = app.longitudinal(T2, ug, wgd)
    Vair = v_app + rs["dV_air_ms"]
    out["wind_shear"] = {"V_app_kt": v_app / KT, "VS0_kt": vs0 / KT, "headwind_loss_ms": dU, "downdraft_ms": Wd,
                         "V_min_kt": float(Vair.min() / KT), "V_min_over_VS0": float(Vair.min() / vs0),
                         "h_loss_m": float(-rs["dh_m"].min()),
                         "t_min_s": float(T2[int(np.argmin(Vair))]),
                         "series": {"t": T2[::5].round(3).tolist(), "V_kt": (Vair[::5] / KT).round(3).tolist(),
                                    "dh_m": rs["dh_m"][::5].round(3).tolist(),
                                    "theta_deg": rs["theta_deg"][::5].round(4).tolist()}}
    if Vair.min() < 1.05 * vs0:
        out["warnings"].append(f"Сдвиг ветра на заходе (−{dU:.0f} м/с встречного, нисходящий {Wd:.0f} м/с): "
                               f"скорость падает до {Vair.min() / vs0:.2f}·VS0 — нужен запас скорости "
                               "(+½ порыва) и немедленная прибавка режима.")
    out["animations"].append(_anim("Сдвиг ветра на заходе", app, T2, rs, None, 5))

    # ---------- турбулентность (заход, h = 150 м и крейсер)
    turb = []
    T3 = np.arange(0.0, 90.0, 0.02)
    app_p = WindModel(ac, aero, stab, h_app, v_app, m.mlw, "landing", pilot=True)
    for cond, model, hh in (("Заход на посадку", app_p, h_app),
                            ("Крейсер", WindModel(ac, aero, stab, op.cruise_altitude_m, _cruise_tas(ac),
                                                  m.mtow - 0.4 * m.max_fuel, pilot=True), op.cruise_altitude_m)):
        for k, lvl in enumerate(INTENSITY):
            p = dryden_params(hh, lvl)
            g = dryden_series(T3, model.V, p, seed + k)
            rl_ = model.longitudinal(T3, g["ug"], g["wg"])
            rt_ = model.lateral(T3, g["vg"])
            row = {"condition": cond, "intensity": lvl, "h_m": hh, "V_kt": model.V / KT,
                   "sigma_w_ms": p["sw"], "L_w_m": p["Lw"],
                   "n_rms": float(rl_["dn"].std()), "n_peak": float(np.abs(rl_["dn"]).max()),
                   "phi_rms_deg": float(rt_["phi_deg"].std()), "phi_peak_deg": float(np.abs(rt_["phi_deg"]).max()),
                   "theta_rms_deg": float(rl_["theta_deg"].std()),
                   "V_rms_kt": float(rl_["dV_air_ms"].std() / KT),
                   "dh_peak_m": float(np.abs(rl_["dh_m"] - np.mean(rl_["dh_m"])).max())}
            row["ride"] = ("комфортно" if row["n_rms"] < 0.05 else "ощутимая болтанка" if row["n_rms"] < 0.15 else
                           "сильная болтанка" if row["n_rms"] < 0.3 else "опасно")
            turb.append(row)
            if cond == "Заход на посадку" and lvl == "умеренная":
                n_show = int(30 / 0.02)
                cut = lambda d: {kk: (v[:n_show] if isinstance(v, np.ndarray) else v) for kk, v in d.items()}
                out["animations"].append(_anim("Турбулентность умеренная, заход", model, T3[:n_show],
                                               cut(rl_), cut(rt_), 3))
            if cond == "Заход на посадку" and lvl == "сильная" and row["phi_peak_deg"] > 30:
                out["warnings"].append(f"Сильная турбулентность на заходе: крен до {row['phi_peak_deg']:.0f}° "
                                       "при удержании крена пилотом — заход не рекомендуется.")
    out["turbulence"] = turb

    # ---------- боковой ветер на посадке
    cw = crosswind_analysis(ac, app.d, v_app)
    req = 0.2 * vs0
    cw["required_ms"] = req
    cw["V_app_kt"] = v_app / KT
    cw["ok"] = cw["limit_ms"] >= req
    out["crosswind"] = cw
    if not cw["ok"]:
        out["warnings"].append(f"Предельный боковой ветер {cw['limit_ms']:.1f} м/с меньше 0.2·VS0 = {req:.1f} м/с "
                               f"(ограничивает {cw['limit_reason']}).")
    vcw = min(cw["limit_ms"], max(req, 5.0))
    out["animations"].append(_crosswind_anim(app, cw, vcw))

    # ---------- стоянка
    out["parked"] = parked_wind(ac, aero, ground)

    # ---------- взлёт и посадка в ветер
    rows = []
    for w in (-5.0, -2.5, 0.0, 5.0, 10.0, 15.0):
        to, la = perf.takeoff(wind=w), perf.landing(wind=w)
        rows.append({"wind_ms": w, "takeoff_roll_m": to["ground_roll_m"], "takeoff_50ft_m": to["distance_to_obstacle_m"],
                     "landing_m": la["landing_distance_m"]})
    out["field"] = rows
    # дальность и время полёта в ветер (крейсер)
    vcr = _cruise_tas(ac)
    out["range_factor"] = [{"wind_ms": w, "ground_speed_kt": (vcr - w) / KT, "range_factor": (vcr - w) / vcr}
                           for w in (-20, -10, 0, 10, 20)]
    return out


def _cruise_tas(ac):
    from .model import cruise_speed
    return cruise_speed(ac)


def _anim(name, model, t, lon, lat, step):
    """Временные ряды для 3D-анимации (углы в градусах, смещения в метрах, ветер в м/с)."""
    n = len(t)
    z = np.zeros(n)
    a = {"name": name, "V": model.V, "t": np.asarray(t)[::step].round(3).tolist()}
    pick = lambda d, k: np.asarray(d[k]) if d is not None else z
    for key, d, k in (("theta", lon, "theta_deg"), ("dh", lon, "dh_m"), ("n", lon, "dn"),
                      ("alpha", lon, "alpha_deg"), ("ug", lon, "ug"), ("wg", lon, "wg"),
                      ("phi", lat, "phi_deg"), ("psi", lat, "psi_deg"), ("dy", lat, "dy_m"),
                      ("beta", lat, "beta_deg"), ("vg", lat, "vg")):
        a[key] = pick(d, k)[::step].round(4).tolist()
    a["crab"] = 0.0
    a["wind"] = 0.0
    return a


def _crosswind_anim(model, cw, vcw):
    """Боковой ветер на посадке: сначала снос (курс против ветра), затем скольжение «крылом вниз»."""
    t = np.arange(0.0, 16.0001, 0.05)
    beta = math.asin(min(vcw / model.V, 0.9))
    da, dr, phi = crosswind_trim(model.d, beta)
    k = np.clip((t - 8) / 2, 0, 1)                                           # 8…10 с — переход к скольжению
    k = 0.5 * (1 - np.cos(np.pi * k))
    z = np.zeros_like(t)
    return {"name": f"Боковой ветер {vcw:.1f} м/с: снос → скольжение", "V": model.V, "t": t.round(3).tolist(),
            "theta": z.tolist(), "dh": z.tolist(), "n": z.tolist(), "alpha": z.tolist(), "ug": z.tolist(),
            "wg": z.tolist(), "phi": (math.degrees(phi) * k).round(4).tolist(),
            "psi": (math.degrees(beta) * (1 - k)).round(4).tolist(), "dy": z.tolist(),
            "beta": (math.degrees(beta) * k).round(4).tolist(), "vg": np.full_like(t, -vcw).round(3).tolist(),
            "crab": math.degrees(beta), "wind": vcw,
            "info": f"угол сноса {math.degrees(beta):.1f}°; скольжение: элероны {math.degrees(abs(da)):.1f}°, "
                    f"руль направления {math.degrees(abs(dr)):.1f}°, крен {math.degrees(abs(phi)):.1f}°"}
