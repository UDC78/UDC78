"""Диаграмма V-n (манёвренные + порывные перегрузки) по CS-23 / CS-25 / MIL-A-8861, формула Пратта."""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import RHO0, isa
from .model import Aircraft
from .units import FT, G0, KT


def gust_factor(ac, aero, h: float):
    """μg и Kg (Пратт–Уолкер)."""
    ws = ac.mass.mtow * G0 / ac.wing.area
    a = aero.cl_alpha(0.3)
    rho = isa(h).rho
    mu = 2 * ws / (rho * aero.pf.mac * a * G0)
    return mu, 0.88 * mu / (5.3 + mu), a, ws


def vn_diagram(ac: Aircraft, aero, perf, h: float = 0.0) -> dict:
    op = ac.operations
    W = ac.mass.mtow
    nmax = perf.n_limit()
    cs25 = op.certification in ("CS-25", "MIL")
    if op.n_limit_neg < 0:
        nmin = op.n_limit_neg
    else:
        nmin = -1.0 if op.certification == "CS-25" else -0.4 * nmax
    clmax = aero.clmax("clean")
    clmin = -0.8 * clmax * 0.6
    S = ac.wing.area
    vs1 = math.sqrt(2 * W * G0 / (RHO0 * S * clmax))
    vc = op.vmo_kt * KT
    vd = 1.25 * vc if cs25 else 1.4 * vc
    va = vs1 * math.sqrt(nmax)
    vs_neg = math.sqrt(2 * W * G0 / (RHO0 * S * abs(clmin)))
    vg = vs_neg * math.sqrt(abs(nmin))

    V = np.linspace(0, vd, 200)
    q = 0.5 * RHO0 * V**2
    n_pos = np.minimum(q * S * clmax / (W * G0), nmax)
    n_neg = np.maximum(q * S * clmin / (W * G0), nmin)
    # отрицательная граница между VC и VD линейно к 0
    n_neg = np.where(V > vc, nmin * (vd - V) / (vd - vc), n_neg)

    mu, kg, a, ws = gust_factor(ac, aero, h)
    gusts = {"VB": 66 * FT, "VC": 50 * FT, "VD": 25 * FT}
    vb = vs1 * math.sqrt(1 + kg * RHO0 * gusts["VB"] * vc * a / (2 * ws))
    vb = min(vb, vc)
    lines = {}
    for name, ude in gusts.items():
        vv = np.linspace(0, {"VB": vb, "VC": vc, "VD": vd}[name], 50)
        dn = kg * RHO0 * ude * vv * a / (2 * ws)
        lines[name] = {"V_kt": (vv / KT).tolist(), "n_pos": (1 + dn).tolist(),
                       "n_neg": (1 - dn).tolist(), "Ude_ms": ude}
    n_gust_vc = 1 + kg * RHO0 * gusts["VC"] * vc * a / (2 * ws)
    n_gust_vd = 1 + kg * RHO0 * gusts["VD"] * vd * a / (2 * ws)
    n_design = max(nmax, n_gust_vc, n_gust_vd)
    return {
        "speeds_kt": {"VS1": vs1 / KT, "VA": va / KT, "VB": vb / KT, "VC": vc / KT,
                      "VD": vd / KT, "VG": vg / KT},
        "n_limit_pos": nmax, "n_limit_neg": nmin,
        "n_gust_VC": n_gust_vc, "n_gust_VD": n_gust_vd,
        "n_design_limit": n_design, "n_ultimate": n_design * ac.structure.safety_factor,
        "gust_mu": mu, "gust_Kg": kg,
        "manoeuvre": {"V_kt": (V / KT).tolist(), "n_pos": n_pos.tolist(), "n_neg": n_neg.tolist()},
        "gust_lines": lines,
        "certification": op.certification,
    }
