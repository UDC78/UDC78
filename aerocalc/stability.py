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
    power = power_effects(ac, aero, h_n, a, at, deda, VH) if ac.propulsion.type == "propeller" else None
    if power:
        notes += power["notes"]
    return {
        "power": power,
        "neutral_point_mac": h_n, "x_neutral_point_m": pf.x_le_mac + h_n * c,
        "wing_ac_mac": h_ac, "downwash_gradient": deda, "tail_lift_slope": at,
        "VH": VH, "VV": VV, "fuselage_cm_alpha": cma_f,
        "static_margin_fwd": sm_fwd, "static_margin_aft": sm_aft,
        "cm_alpha_aft_cg": -a * sm_aft, "notes": notes,
        "x_le_mac_m": pf.x_le_mac, "mac_m": c, "wing_lift_slope": a, "htail_aspect_ratio": htail_aspect_ratio(ac),
    }


def prop_x_from_nose(ac) -> float:
    p = ac.propulsion
    if p.prop_x_m:
        return p.prop_x_m
    return 0.0 if p.placement == "tractor" else ac.fuselage.length


def power_effects(ac, aero, h_n0: float, a: float, at: float, deda: float, VH: float) -> dict:
    """Влияние работающего винта на устойчивость (режим набора, 1.3·VS1, H = 0, взлётная мощность).

    Нормальная сила винта (как дополнительная несущая поверхность в плоскости диска; dCNp/dα по
    числу лопастей, скос потока перед крылом / за крылом), обдув ГО струёй винта, момент от линии
    тяги и его изменение со скоростью (T·V ≈ const ⇒ dCm/dCL = 1.5·CmT/CL), путевая устойчивость.
    """
    from .atmosphere import isa
    from .propulsion import Engine
    from .units import G0
    p, pf = ac.propulsion, aero.pf
    S, c, b = ac.wing.area, pf.mac, ac.wing.span
    rho = isa(0.0).rho
    W = ac.mass.mtow * G0
    V = 1.3 * math.sqrt(2 * W / (rho * S * aero.clmax("clean")))
    q = 0.5 * rho * V * V
    CL = W / (q * S)
    T = Engine(ac).thrust(V, 0.0)
    D = p.prop_diameter
    A = math.pi * D * D / 4 * p.engines
    x_p = prop_x_from_nose(ac)
    h_p = (x_p - pf.x_le_mac) / c
    x_cg = pf.x_le_mac + ac.mass.cg_aft * c
    tractor = x_p < pf.x_le_mac + 0.25 * c
    k_flow = (1 + 0.3) if tractor else (1 - deda)            # подсос перед крылом / скос за крылом
    dcn = 0.15 * max(p.prop_blades, 2)                      # dCNp/dα на площадь диска, 1/рад
    Np = dcn * A / S * k_flow
    dh_prop = Np * (h_p - h_n0) / (a + Np)
    # обдув ГО
    tt = ac.fuselage.tail_type
    if tt == "T":
        cov = 0.0
    elif tt == "twin_boom":
        b_ht = ac.tail_booms.spacing_m if ac.tail_booms.htail_between_booms else \
            math.sqrt(ac.htail.area * ac.htail.aspect_ratio)
        cov = min(1.0, 0.9 * D / b_ht)
    else:
        b_ht = math.sqrt(ac.htail.area * htail_aspect_ratio(ac))
        cov = min(1.0, 0.9 * D * math.sqrt(p.engines) / b_ht) if tractor else 0.0
    x_ht = pf.x_ac + ac.htail.arm
    if x_ht < x_p:                                          # ГО впереди винта — струя на него не попадает
        cov = 0.0
    Tc = T / (q * A)
    d_eta = 0.7 * cov * Tc
    deda_on = deda * (1 + cov * Tc / (1 + Tc))              # струя увеличивает скос потока у ГО
    eta = ac.htail.efficiency
    dh_slip = VH * at / a * ((eta + d_eta) * (1 - deda_on) - eta * (1 - deda))
    # линия тяги
    CmT = -T * p.thrust_line_z_m / (q * S * c)
    dh_T = -1.5 * CmT / CL
    h_on = h_n0 + dh_prop + dh_slip + dh_T
    tau = ac.controls.elevator_tau if not ac.controls.stabilator else 1.0
    cm_de = -ac.htail.efficiency * VH * at * tau
    d_trim = -CmT / cm_de if cm_de else 0.0
    dcnb = -Np * (x_cg - x_p) / b                          # тянущий — дестабилизирует
    notes = []
    sm_on = h_on - ac.mass.cg_aft
    if sm_on < 0.05 <= h_n0 - ac.mass.cg_aft:
        notes.append(f"На взлётной мощности запас устойчивости падает до {100 * sm_on:.1f} % САХ "
                     "(нормальная сила винта, линия тяги)")
    return {"V_ms": V, "CL": CL, "thrust_N": T, "Tc": Tc, "downwash_gradient_power_on": deda_on, "x_prop_m": x_p, "placement": p.placement,
            "prop_normal_force_dCN_da": dcn, "inflow_factor": k_flow,
            "dh_prop": dh_prop, "slipstream_coverage": cov, "d_eta_tail": d_eta, "dh_slipstream": dh_slip,
            "Cm_thrust": CmT, "dh_thrust_line": dh_T, "neutral_point_power_on_mac": h_on,
            "static_margin_aft_power_on": sm_on, "static_margin_fwd_power_on": h_on - ac.mass.cg_fwd,
            "elevator_trim_change_deg": math.degrees(d_trim), "dCn_beta_prop": dcnb, "notes": notes}
