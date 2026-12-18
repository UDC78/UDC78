"""Статическая продольная устойчивость: фокус самолёта (нейтральная точка),
запас устойчивости по центровкам, коэффициенты статических моментов оперения."""
from __future__ import annotations

import math

import numpy as np

from .model import Aircraft

# Raymer, рис. 16.14: K_fus(положение 1/4 корневой хорды в долях длины фюзеляжа), 1/град
_KF_X = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
_KF_Y = [0.0036, 0.006, 0.0105, 0.017, 0.027, 0.041]


def htail_aspect_ratio(ac) -> float:
    """Удлинение ГО; в двухбалочной схеме с ГО между балками размах ГО = расстояние между балками."""
    if ac.fuselage.tail_type == "twin_boom" and ac.tail_booms.htail_between_booms:
        return ac.tail_booms.spacing_m**2 / ac.htail.area
    return ac.htail.aspect_ratio


def tail_lift_slope(t, aspect_ratio: float | None = None) -> float:
    A = t.aspect_ratio if aspect_ratio is None else aspect_ratio
    sw = math.radians(t.sweep_c4_deg)
    return 2 * math.pi * A / (2 + math.sqrt(4 + A**2 * (1 + math.tan(sw) ** 2) / 0.95**2))


def static_stability(ac: Aircraft, aero) -> dict:
    pf = aero.pf
    S, c = ac.wing.area, pf.mac
    a = aero.cl_alpha(0.3)
    at = tail_lift_slope(ac.htail, htail_aspect_ratio(ac))
    deda = 2 * a / (math.pi * aero.AR)
    if ac.fuselage.tail_type.upper() == "T":
        deda *= 0.8                      # ГО выше следа
    VH = ac.htail.area * ac.htail.arm / (S * c)
    VV = ac.vtail.area * ac.vtail.arm / (S * ac.wing.span)
    h_ac = (pf.x_ac - pf.x_le_mac) / c
    # дестабилизирующий вклад фюзеляжа (Gilruth / Raymer)
    xc4 = (ac.wing.x_le_root + 0.25 * pf.cr) / ac.fuselage.length
    kf = float(np.interp(xc4, _KF_X, _KF_Y))
    cma_f = kf * ac.fuselage.diameter**2 * ac.fuselage.length / (c * S) * 57.3
    eta = ac.htail.efficiency
    h_n = h_ac + eta * VH * at / a * (1 - deda) - cma_f / a
    sm_fwd = h_n - ac.mass.cg_fwd
    sm_aft = h_n - ac.mass.cg_aft
    notes = []
    if sm_aft < 0.05:
        notes.append("Запас статической устойчивости на задней центровке < 5 % САХ — "
                     "требуется сдвинуть центровку вперёд или увеличить ГО")
    if sm_fwd > 0.40:
        notes.append("Очень большой запас на передней центровке — возможна нехватка "
                     "балансировочного отклонения руля высоты на посадке")
    if not 0.4 <= VH <= 1.2:
        notes.append(f"Коэффициент статического момента ГО V_H = {VH:.2f} вне типичного диапазона 0.4…1.2")
    if not 0.02 <= VV <= 0.10:
        notes.append(f"Коэффициент статического момента ВО V_V = {VV:.3f} вне диапазона 0.02…0.10")
    return {
        "neutral_point_mac": h_n, "x_neutral_point_m": pf.x_le_mac + h_n * c,
        "wing_ac_mac": h_ac, "downwash_gradient": deda, "tail_lift_slope": at,
        "VH": VH, "VV": VV, "fuselage_cm_alpha": cma_f,
        "static_margin_fwd": sm_fwd, "static_margin_aft": sm_aft,
        "cm_alpha_aft_cg": -a * sm_aft, "notes": notes,
        "x_le_mac_m": pf.x_le_mac, "mac_m": c, "wing_lift_slope": a, "htail_aspect_ratio": htail_aspect_ratio(ac),
    }
