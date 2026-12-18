"""Динамика полёта и управляемость.

* Производные устойчивости и управляемости (DATCOM/Roskam/Nelson, приближённо).
* Линеаризованные уравнения продольного (u, w, q, θ) и бокового (β, p, r, φ) движения.
* Собственные движения: короткопериодическое, фугоидное, голландский шаг, крен, спираль.
* Оценка уровней пилотажных характеристик по MIL-F-8785C (ζ, ωn, CAP, τR, T2).
* Синтез простой системы улучшения устойчивости (ЭДСУ: обратные связи по α и q)
  для статически неустойчивых или плохо демпфированных компоновок.
* Балансировка: δв(V), расход руля на единицу перегрузки, манёвренная точка.
* Переходные процессы на ступенчатое отклонение органов управления.
* Склонность к сваливанию в штопор: Cnβ,dyn и LCDP (Weissman) по углу атаки.
"""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import isa
from .stability import tail_lift_slope
from .units import G0, KT

ROSKAM_RADII = {"IV": (0.23, 0.38, 0.52), "III": (0.32, 0.34, 0.47), "II": (0.30, 0.29, 0.44),
                "I": (0.25, 0.38, 0.39)}


def inertia(ac, mass):
    i = ac.inertia
    if i.Ixx > 0 and i.Iyy > 0 and i.Izz > 0:
        return i.Ixx, i.Iyy, i.Izz
    rx, ry, rz = ROSKAM_RADII.get(ac.operations.aircraft_class, ROSKAM_RADII["I"])
    b, L = ac.wing.span, ac.fuselage.length
    return (mass * (b * rx / 2) ** 2, mass * (L * ry / 2) ** 2, mass * ((b + L) / 2 * rz / 2) ** 2)


# ---------------------------------------------------------------- критерии MIL-F-8785C

def level_short_period(zeta, cap, cat):
    lim1 = {"A": (0.35, 1.30, 0.28, 3.6), "B": (0.30, 2.0, 0.085, 3.6), "C": (0.35, 1.30, 0.16, 3.6)}[cat]
    lim2 = {"A": (0.25, 2.0, 0.16, 10), "B": (0.20, 2.0, 0.038, 10), "C": (0.25, 2.0, 0.05, 10)}[cat]
    if zeta is None:
        return 3
    if lim1[0] <= zeta <= lim1[1] and lim1[2] <= cap <= lim1[3]:
        return 1
    if lim2[0] <= zeta <= lim2[1] and lim2[2] <= cap <= lim2[3]:
        return 2
    return 3


def level_phugoid(zeta, t2):
    if zeta is not None and zeta >= 0.04:
        return 1
    if zeta is not None and zeta >= 0:
        return 2
    return 3 if (t2 is None or t2 >= 55) else 4


def level_dutch(zeta, wn, cls, cat):
    if cat == "B":
        l1 = (0.08, 0.15, 0.4)
    elif cat == "A":
        l1 = (0.19, 0.35, 1.0 if cls in ("I", "IV") else 0.4)
    else:
        l1 = (0.08, 0.15, 1.0 if cls in ("I", "IV") else 0.4)
    if zeta is None:
        return 3
    if zeta >= l1[0] and zeta * wn >= l1[1] and wn >= l1[2]:
        return 1
    if zeta >= 0.02 and zeta * wn >= 0.05 and wn >= 0.4:
        return 2
    return 3


def level_roll(tau, cls, cat):
    if tau is None:
        return 3
    t1 = 1.4 if (cat == "B" or cls in ("II", "III")) else 1.0
    t2 = 3.0 if (cat == "B" or cls in ("II", "III")) else 1.4
    return 1 if tau <= t1 else 2 if tau <= t2 else 3


def level_spiral(t2_double, cat):
    if t2_double is None:          # устойчива
        return 1
    l1 = 20 if cat == "B" else 12
    return 1 if t2_double >= l1 else 2 if t2_double >= 8 else 3 if t2_double >= 4 else 4


def _mode(lam):
    wn = abs(lam)
    zeta = -lam.real / wn if wn > 0 else None
    return {"re": float(lam.real), "im": float(abs(lam.imag)), "wn": float(wn),
            "zeta": None if zeta is None else float(zeta),
            "period_s": float(2 * math.pi / abs(lam.imag)) if abs(lam.imag) > 1e-9 else None,
            "t_half_s": float(math.log(2) / -lam.real) if lam.real < 0 else None,
            "t_double_s": float(math.log(2) / lam.real) if lam.real > 0 else None}


def _simulate(A, B, u_fun, T=10.0, dt=0.01, limit=None):
    n = A.shape[0]
    x = np.zeros(n)
    out = [x.copy()]
    t = 0.0
    while t < T - 1e-9:
        f = lambda xx, tt: A @ xx + B * u_fun(tt)
        k1 = f(x, t)
        k2 = f(x + dt / 2 * k1, t + dt / 2)
        k3 = f(x + dt / 2 * k2, t + dt / 2)
        k4 = f(x + dt * k3, t + dt)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        out.append(x.copy())
        if limit is not None and not limit(x):
            break
    return np.arange(len(out)) * dt, np.array(out)


class FlightDynamics:
    def __init__(self, ac, aero, stab):
        self.ac, self.aero, self.stab = ac, aero, stab

    def derivatives(self, h, M, mass, config="clean", cg=None):
        ac, aero, st = self.ac, self.aero, self.stab
        at = isa(h)
        u0 = M * at.a
        q = 0.5 * at.rho * u0**2
        S, c, b = ac.wing.area, aero.pf.mac, ac.wing.span
        W = mass * G0
        CL = W / (q * S)
        CD = float(aero.cd(CL, M, h, config))
        CLa = aero.cl_alpha(M)
        dM = 0.01
        CDu = M * (float(aero.cd(CL, M + dM, h)) - float(aero.cd(CL, max(M - dM, 0.05), h))) / (2 * dM)
        CLu = M**2 / (1 - M**2) * CL if M < 0.85 else 0.0
        cg = (ac.mass.cg_fwd + ac.mass.cg_aft) / 2 if cg is None else cg
        h_n = st["neutral_point_mac"] + (aero.h_ac(M) - 0.25)
        SM = h_n - cg
        at_ = tail_lift_slope(ac.htail)
        eta = ac.htail.efficiency
        VH = st["VH"]
        lt_c = ac.htail.arm / c
        deda = st["downwash_gradient"]
        tau = 1.0 if ac.controls.stabilator else ac.controls.elevator_tau
        d = {
            "CL": CL, "CD": CD, "CLa": CLa, "CDa": 2 * aero.k_factor(config, mach=M) * CL * CLa,
            "CDu": CDu, "CLu": CLu, "CMa": -CLa * SM, "static_margin": SM, "h_n": h_n, "cg": cg,
            "CMq": -2.2 * at_ * eta * VH * lt_c, "CMad": -2 * at_ * eta * VH * lt_c * deda,
            "CLq": 2 * at_ * eta * VH, "CLde": at_ * eta * ac.htail.area / S * tau,
            "CMde": -at_ * eta * VH * tau,
        }
        # боковые
        vt = ac.vtail
        av = tail_lift_slope(type(vt)(area=vt.area, arm=vt.arm, aspect_ratio=1.55 * vt.aspect_ratio,
                                      sweep_c4_deg=vt.sweep_c4_deg))
        hv = math.sqrt(vt.area * vt.aspect_ratio)
        zv = ac.fuselage.diameter / 2 + 0.4 * hv
        lv = vt.arm
        Sv = vt.area
        VV = Sv * lv / (S * b)
        lam = ac.wing.taper
        cla_w = aero.vlm_cla
        vol = 0.6 * math.pi / 4 * ac.fuselage.diameter**2 * ac.fuselage.length
        ct = ac.controls
        y1, y2 = ct.aileron_eta_in * aero.pf.semi, ct.aileron_eta_out * aero.pf.semi
        yy = np.linspace(y1, y2, 50)
        int_cy = float(np.trapezoid(aero.pf.chord(yy) * yy, yy))
        Clda = 2 * cla_w * ct.aileron_tau * int_cy / (S * b)
        d.update({
            "av": av, "zv": zv,
            "CYb": -1.15 * av * 0.95 * Sv / S,
            "Cnb_v": av * 0.95 * VV, "Cnb_f": -1.3 * vol / (S * b),
            "Clb_dihedral": -(cla_w * math.radians(ac.wing.dihedral_deg) / 6) * (1 + 2 * lam) / (1 + lam),
            "Clb_sweep_per_CL": -math.tan(aero.sweep_c4) * (1 + 2 * lam) / (6 * (1 + lam)),
            "Clb_v": -av * 0.95 * Sv / S * zv / b,
            "Clp": -(aero.cl_alpha(M) / 12) * (1 + 3 * lam) / (1 + lam),
            "Cnp": -CL / 8,
            "Clr": CL / 4 + 2 * av * Sv * zv * lv / (S * b * b),
            "Cnr": -2 * av * 0.95 * VV * lv / b - 0.02,
            "CYr": 2 * av * 0.95 * Sv * lv / (S * b),
            "Clda": Clda, "Cnda": -0.15 * CL * Clda,
            "CYdr": av * 0.95 * Sv / S * ct.rudder_tau,
            "Cndr": -av * 0.95 * VV * ct.rudder_tau,
        })
        d["Clb"] = d["Clb_dihedral"] + d["Clb_v"] + d["Clb_sweep_per_CL"] * CL
        d["Cnb"] = d["Cnb_v"] + d["Cnb_f"]
        d["Cldr"] = d["CYdr"] * zv / b
        d.update({"q": q, "u0": u0, "mass": mass, "h": h, "M": M})
        return d

    def matrices(self, d):
        ac = self.ac
        S, c, b = ac.wing.area, self.aero.pf.mac, ac.wing.span
        q, u0, m = d["q"], d["u0"], d["mass"]
        Ix, Iy, Iz = inertia(ac, m)
        Xu = -(d["CDu"] + 2 * d["CD"]) * q * S / (m * u0)
        Xw = -(d["CDa"] - d["CL"]) * q * S / (m * u0)
        Zu = -(d["CLu"] + 2 * d["CL"]) * q * S / (m * u0)
        Zw = -(d["CLa"] + d["CD"]) * q * S / (m * u0)
        Mw = d["CMa"] * q * S * c / (u0 * Iy)
        Mwd = d["CMad"] * c / (2 * u0) * q * S * c / (u0 * Iy)
        Mq = d["CMq"] * c / (2 * u0) * q * S * c / Iy
        Zde = -d["CLde"] * q * S / m
        Mde = d["CMde"] * q * S * c / Iy
        A_lon = np.array([[Xu, Xw, 0, -G0],
                          [Zu, Zw, u0, 0],
                          [Mwd * Zu, Mw + Mwd * Zw, Mq + Mwd * u0, 0],
                          [0, 0, 1, 0]])
        B_lon = np.array([0, Zde, Mde + Mwd * Zde, 0])
        Yb = q * S * d["CYb"] / m
        Yr = q * S * b * d["CYr"] / (2 * m * u0)
        Lb, Lp, Lr = (q * S * b * d["Clb"] / Ix, q * S * b * b * d["Clp"] / (2 * Ix * u0),
                      q * S * b * b * d["Clr"] / (2 * Ix * u0))
        Nb, Np_, Nr = (q * S * b * d["Cnb"] / Iz, q * S * b * b * d["Cnp"] / (2 * Iz * u0),
                       q * S * b * b * d["Cnr"] / (2 * Iz * u0))
        A_lat = np.array([[Yb / u0, 0, -(1 - Yr / u0), G0 / u0],
                          [Lb, Lp, Lr, 0],
                          [Nb, Np_, Nr, 0],
                          [0, 1, 0, 0]])
        B_ail = np.array([0, q * S * b * d["Clda"] / Ix, q * S * b * d["Cnda"] / Iz, 0])
        B_rud = np.array([q * S * d["CYdr"] / (m * u0), q * S * b * d["Cldr"] / Ix,
                          q * S * b * d["Cndr"] / Iz, 0])
        return {"A_lon": A_lon, "B_lon": B_lon, "A_lat": A_lat, "B_ail": B_ail, "B_rud": B_rud,
                "short": {"Za_u0": Zw, "Ma": Mw * u0 + Mwd * Zw * u0, "Mq": Mq + Mwd * u0, "Mde": Mde},
                "inertia": (Ix, Iy, Iz)}

    @staticmethod
    def long_modes(A):
        lam = np.linalg.eigvals(A)
        cpx = sorted([l for l in lam if l.imag > 1e-6], key=abs)
        real = sorted([l for l in lam if abs(l.imag) <= 1e-6], key=lambda l: -abs(l))
        sp = ph = None
        sp_real = None
        if len(cpx) == 2:
            ph, sp = cpx[0], cpx[1]
        elif len(cpx) == 1:
            if real and abs(cpx[0]) < max(abs(r) for r in real):
                ph, sp_real = cpx[0], real[:2]
            else:
                sp = cpx[0]
                sp_real = None
        else:
            sp_real = real[:2]
        out = {"eigenvalues": [[float(l.real), float(l.imag)] for l in lam]}
        out["short_period"] = _mode(sp) if sp is not None else {
            "aperiodic": True, "roots": [float(r.real) for r in (sp_real or [])],
            "t_double_s": max([math.log(2) / r.real for r in (sp_real or []) if r.real > 0], default=None),
            "zeta": None, "wn": float(math.sqrt(abs((sp_real[0] * sp_real[1]).real))) if sp_real and len(sp_real) == 2 else None}
        out["phugoid"] = _mode(ph) if ph is not None else {"aperiodic": True, "zeta": None, "t_double_s": None}
        return out

    @staticmethod
    def lat_modes(A):
        lam = np.linalg.eigvals(A)
        cpx = [l for l in lam if l.imag > 1e-6]
        real = sorted([l for l in lam if abs(l.imag) <= 1e-6], key=lambda l: -abs(l))
        out = {"eigenvalues": [[float(l.real), float(l.imag)] for l in lam]}
        out["dutch_roll"] = _mode(cpx[0]) if cpx else {"zeta": None, "wn": 0.0}
        if len(real) >= 2:
            roll, spiral = real[0], real[-1]
            out["roll"] = {"root": float(roll.real), "tau_s": float(-1 / roll.real) if roll.real < 0 else None}
            out["spiral"] = {"root": float(spiral.real),
                             "t_double_s": float(math.log(2) / spiral.real) if spiral.real > 0 else None,
                             "t_half_s": float(math.log(2) / -spiral.real) if spiral.real < 0 else None}
        else:
            out["roll"] = {"root": None, "tau_s": None, "note": "крен-спираль связаны (lateral phugoid)"}
            out["spiral"] = {"root": None, "t_double_s": None}
        return out

    def sas(self, mats, d, zeta_t=0.7, cap_t=1.0):
        """Обратные связи δв = −Kα·α − Kq·q, размещающие корни короткопериодического движения."""
        s = mats["short"]
        n_a = d["CLa"] * d["q"] * self.ac.wing.area / (d["mass"] * G0)
        wn = math.sqrt(cap_t * n_a)
        Za, Ma, Mq, Md = s["Za_u0"], s["Ma"], s["Mq"], s["Mde"]
        Kq = (Za + Mq + 2 * zeta_t * wn) / Md
        Ka = (wn**2 - Za * (Mq - Md * Kq) + Ma) / Md
        u0 = d["u0"]
        A = mats["A_lon"] - np.outer(mats["B_lon"], np.array([0, Ka / u0, Kq, 0]))
        return {"K_alpha_deg_per_deg": Ka, "K_q_deg_per_deg_s": Kq, "target_zeta": zeta_t,
                "target_wn": wn, "A_cl": A}

    def yaw_damper(self, mats, cls, cat, target=0.4):
        """Демпфер рыскания δн = K_r·r: минимальный коэффициент, дающий ζ голландского шага ≥ target."""
        best = None
        for Kr in np.linspace(0, 4, 81):
            A = mats["A_lat"] + np.outer(mats["B_rud"], np.array([0, 0, Kr, 0]))
            lat = self.lat_modes(A)
            z = lat["dutch_roll"].get("zeta")
            if z is None:
                continue
            if best is None or z > best[1]:
                best = (Kr, z, lat)
            if z >= target:
                best = (Kr, z, lat)
                break
        Kr, z, lat = best
        dr = lat["dutch_roll"]
        return {"K_r_deg_per_deg_s": float(Kr), "closed_loop": lat,
                "level_dutch_roll": level_dutch(dr.get("zeta"), dr.get("wn", 0), cls, cat)}

    def maneuver_and_trim(self, d, n_samples=12):
        ac = self.ac
        m = d["mass"]
        S, c = ac.wing.area, self.aero.pf.mac
        rho = isa(d["h"]).rho
        CW = d["CL"]
        qhat = CW * rho * S * c / (4 * m)                   # q̂ на единицу (n − 1)
        Am = np.array([[d["CLa"], d["CLde"]], [d["CMa"], d["CMde"]]])
        rhs = np.array([CW, -d["CMq"] * qhat])
        try:
            da, dde = np.linalg.solve(Am, rhs)
        except np.linalg.LinAlgError:
            da, dde = float("nan"), float("nan")
        mu = 2 * m / (rho * S * c)
        h_m = d["h_n"] - d["CMq"] / (2 * mu)
        # δв(V) с балансировкой δв = 0 на исходном режиме
        CM0 = -d["CMa"] * CW / d["CLa"]
        den = d["CMde"] - d["CMa"] * d["CLde"] / d["CLa"]
        rows = []
        at = isa(d["h"])
        vs = math.sqrt(2 * m * G0 / (at.rho * S * self.aero.clmax()))
        for V in np.linspace(1.15 * vs, min(1.6 * d["u0"], self.ac.operations.vmo_kt * KT / math.sqrt(at.sigma)),
                             n_samples):
            CL = m * G0 / (0.5 * at.rho * V**2 * S)
            de = (-CM0 - d["CMa"] * CL / d["CLa"]) / den
            rows.append({"V_kt": V / KT, "delta_e_deg": math.degrees(de)})
        return {"delta_e_per_g_deg": math.degrees(dde), "alpha_per_g_deg": math.degrees(da),
                "maneuver_point_mac": h_m, "maneuver_margin": h_m - d["cg"], "trim_curve": rows}

    def responses(self, mats, sas=None, T=10.0):
        A, B = mats["A_lon"], mats["B_lon"]
        step = lambda t: math.radians(-1.0)
        lim = lambda x: abs(x[1]) < 0.6 * max(abs(A[1, 2]), 1)          # |α| < ~35°
        out = {}
        for name, AA in (("open", A),) + ((("sas", sas["A_cl"]),) if sas else ()):
            t, X = _simulate(AA, B, step, T, 0.01, lim)
            u0 = A[1, 2]
            out[f"elevator_{name}"] = {"t": t[::5].tolist(), "alpha_deg": np.degrees(X[::5, 1] / u0).tolist(),
                                       "q_deg_s": np.degrees(X[::5, 2]).tolist(),
                                       "theta_deg": np.degrees(X[::5, 3]).tolist(), "du_ms": X[::5, 0].tolist()}
        pulse = lambda t: math.radians(5.0) if t < 1.0 else 0.0
        t, X = _simulate(mats["A_lat"], mats["B_ail"], pulse, T)
        out["aileron"] = {"t": t[::5].tolist(), "beta_deg": np.degrees(X[::5, 0]).tolist(),
                          "p_deg_s": np.degrees(X[::5, 1]).tolist(), "phi_deg": np.degrees(X[::5, 3]).tolist()}
        t, X = _simulate(mats["A_lat"], mats["B_rud"], pulse, T)
        out["rudder"] = {"t": t[::5].tolist(), "beta_deg": np.degrees(X[::5, 0]).tolist(),
                         "r_deg_s": np.degrees(X[::5, 2]).tolist(), "phi_deg": np.degrees(X[::5, 3]).tolist()}
        return out

    def departure(self, d, mats):
        Ix, _, Iz = mats["inertia"]
        al, cl = self.aero.lift_curve("clean", np.linspace(0, 40, 81))
        rows = []
        for a, CL in zip(al, cl):
            eta_v = 1.0 if a < 12 else max(1 - 0.65 * (a - 12) / 23, 0.35)
            Clb = d["Clb_dihedral"] + d["Clb_v"] * eta_v + d["Clb_sweep_per_CL"] * CL
            Cnb = d["Cnb_v"] * eta_v + d["Cnb_f"]
            ar = math.radians(a)
            cnb_dyn = Cnb * math.cos(ar) - Iz / Ix * Clb * math.sin(ar)
            Cnda = -0.15 * CL * d["Clda"]
            lcdp = Cnb - Clb * Cnda / d["Clda"]
            rows.append({"alpha_deg": float(a), "Cnb": Cnb, "Clb": Clb, "Cnb_dyn": cnb_dyn, "LCDP": lcdp})
        first = lambda key: next((r["alpha_deg"] for r in rows if r[key] < 0), None)
        a_dyn, a_lcdp = first("Cnb_dyn"), first("LCDP")
        a_st = math.degrees(self.aero.alpha_stall("clean"))
        lim = min([x for x in (a_dyn, a_lcdp) if x is not None], default=None)
        verdict = ("стоек к сваливанию в штопор в рабочем диапазоне α" if lim is None or lim > a_st + 5 else
                   f"склонность к сваливанию/штопору начиная с α ≈ {lim:.0f}° — требуется ограничитель α в ЭДСУ")
        return {"rows": rows, "alpha_cnb_dyn_negative": a_dyn, "alpha_lcdp_negative": a_lcdp,
                "alpha_stall_deg": a_st, "verdict": verdict}


def analyze_dynamics(ac, aero, stab) -> dict:
    fd = FlightDynamics(ac, aero, stab)
    op = ac.operations
    m = ac.mass
    cls = op.aircraft_class
    conds = []
    mcr = op.cruise_mach if op.cruise_mach > 0 else op.cruise_tas_kt * KT / isa(op.cruise_altitude_m).a
    conds.append(("Крейсерский полёт", op.cruise_altitude_m, mcr, m.mtow - 0.4 * m.max_fuel, "B", "clean"))
    if op.certification == "MIL":
        hc = op.combat_altitude_m or 0.5 * op.cruise_altitude_m
        conds.append(("Манёвренный бой", hc, 0.9, m.oew + 0.5 * m.max_fuel + 0.25 * m.max_payload, "A", "clean"))
    vs0 = math.sqrt(2 * m.mlw * G0 / (1.225 * ac.wing.area * aero.clmax("landing")))
    conds.append(("Заход на посадку", 300.0, 1.3 * vs0 / isa(300).a, m.mlw, "C", "landing"))
    res = {"aircraft_class": cls, "conditions": []}
    for name, h, M, mass, cat, cfg in conds:
        d = fd.derivatives(h, M, mass, cfg)
        mats = fd.matrices(d)
        lon = fd.long_modes(mats["A_lon"])
        lat = fd.lat_modes(mats["A_lat"])
        n_a = d["CLa"] * d["q"] * ac.wing.area / (mass * G0)
        sp = lon["short_period"]
        cap = (sp["wn"] ** 2 / n_a) if sp.get("wn") and not sp.get("aperiodic") else None
        levels = {
            "short_period": level_short_period(sp.get("zeta"), cap or 0, cat) if not sp.get("aperiodic") else 4,
            "phugoid": level_phugoid(lon["phugoid"].get("zeta"), lon["phugoid"].get("t_double_s")),
            "dutch_roll": level_dutch(lat["dutch_roll"].get("zeta"), lat["dutch_roll"].get("wn", 0), cls, cat),
            "roll": level_roll(lat["roll"].get("tau_s"), cls, cat),
            "spiral": level_spiral(lat["spiral"].get("t_double_s"), cat),
        }
        cond = {"name": name, "h_m": h, "mach": M, "mass_kg": mass, "category": cat,
                "V_kt": d["u0"] / KT, "derivatives": {k: v for k, v in d.items() if isinstance(v, float)},
                "inertia_kgm2": list(mats["inertia"]),
                "longitudinal": lon, "lateral": lat, "cap": cap, "n_alpha": n_a, "levels": levels,
                "trim": fd.maneuver_and_trim(d)}
        sas = None
        if levels["short_period"] > 1:
            sas = fd.sas(mats, d)
            lon_cl = fd.long_modes(sas["A_cl"])
            spc = lon_cl["short_period"]
            cap_cl = spc["wn"] ** 2 / n_a if spc.get("wn") and not spc.get("aperiodic") else None
            cond["sas"] = {"K_alpha_deg_per_deg": sas["K_alpha_deg_per_deg"],
                           "K_q_deg_per_deg_s": sas["K_q_deg_per_deg_s"],
                           "closed_loop": lon_cl, "cap": cap_cl,
                           "level_short_period": level_short_period(spc.get("zeta"), cap_cl or 0, cat)
                           if not spc.get("aperiodic") else 4}
        if levels["dutch_roll"] > 1:
            cond["yaw_damper"] = fd.yaw_damper(mats, cls, cat)
        cond["responses"] = fd.responses(mats, sas)
        if cfg == "clean" and (len(res["conditions"]) == 0 or cat == "A"):
            cond["departure"] = fd.departure(d, mats)
        res["conditions"].append(cond)
    return res
