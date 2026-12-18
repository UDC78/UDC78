"""Плечо хвостового оперения и двухбалочная схема (twin boom).

* Компоновка: положение ГО и килей по заданным плечам (htail.arm, vtail.arm — от фокуса крыла
  до фокуса оперения), балки от крыла до оперения.
* Проектировочный расчёт балок: изгиб от расчётной нагрузки ГО, боковой изгиб и кручение от килей,
  толщина стенки трубы, масса, жёсткость, прогиб и закрутка, первая частота «балка + оперение».
* Параметрическое исследование плеча: V_ГО, V_ВО, фокус и запас устойчивости, масса балок,
  сопротивление, частота — для выбора плеча.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .atmosphere import RHO0
from .geometry import Planform
from .units import G0, KT


CL_TAIL = 0.5               # расчётный CL оперения при VD (эксплуатационная нагрузка)
ROT_ALLOW_DEG = 1.5          # допустимый поворот ГО от прогиба балки при эксплуатационной нагрузке


def is_twin_boom(ac) -> bool:
    return ac.fuselage.tail_type == "twin_boom"


def htail_planform(ac) -> Planform:
    """Планформа ГО (обе консоли, корень в y = 0, x_le_root = 0)."""
    t = ac.htail
    if is_twin_boom(ac) and ac.tail_booms.htail_between_booms:
        span = ac.tail_booms.spacing_m
        pf = Planform(t.area, span, 1.0, t.sweep_c4_deg)
    else:
        span = math.sqrt(t.area * t.aspect_ratio)
        pf = Planform(t.area, span, 0.45, t.sweep_c4_deg)
    pf.x_le_root = 0.0
    return pf


def fin_planform(ac) -> Planform:
    """Планформа одного киля (одна «консоль» на всю высоту)."""
    t = ac.vtail
    twin = is_twin_boom(ac) and ac.tail_booms.twin_fins
    area = t.area / 2 if twin else t.area
    h = math.sqrt(t.aspect_ratio * area)
    pf = Planform(area, h, 0.35 if not twin else 0.6, t.sweep_c4_deg)
    pf.semi = h
    pf.tan_le = pf.tan_c4 + (pf.cr - pf.ct) / (4 * h)
    pf.x_le_root = 0.0
    return pf


def _x_le_for_arm(pf: Planform, x_ac_wing: float, arm: float, semi_frac: float) -> float:
    """x передней кромки корня оперения, при котором его фокус (1/4 САХ) на расстоянии arm от фокуса крыла."""
    y_mac = pf.y_mac if semi_frac == 0.5 else pf.semi * semi_frac
    return x_ac_wing + arm - (0.25 * pf.mac + y_mac * pf.tan_le)


def layout(ac, pf_wing: Planform, z_wing: float = 0.0) -> dict:
    """Положение элементов оперения (и балок для двухбалочной схемы)."""
    x_ac = pf_wing.x_ac
    hpf, vpf = htail_planform(ac), fin_planform(ac)
    out = {"x_ac_wing": x_ac, "htail_pf": hpf, "fin_pf": vpf}
    if is_twin_boom(ac):
        tb = ac.tail_booms
        yb = tb.spacing_m / 2
        zb = z_wing + tb.z_offset_m
        x0 = tb.x_start_m if tb.x_start_m > 0 else float(pf_wing.x_le(yb)) + 0.05 * float(pf_wing.chord(yb))
        x_h = _x_le_for_arm(hpf, x_ac, ac.htail.arm, 0.0 if tb.htail_between_booms else 0.5)
        if tb.htail_between_booms:
            x_h = x_ac + ac.htail.arm - 0.25 * hpf.cr
        x_v = x_ac + ac.vtail.arm - (0.25 * vpf.mac + 0.45 * vpf.semi * vpf.tan_le)
        x_end = max(x_h + hpf.cr, x_v + vpf.cr) + 0.6 * tb.diameter_m
        out.update({"booms": True, "y_boom": yb, "z_boom": zb, "x_boom_start": x0, "x_boom_end": x_end,
                    "boom_length": x_end - x0, "x_htail_le": x_h, "z_htail": zb,
                    "x_fin_le": x_v, "z_fin": zb + 0.35 * tb.diameter_m,
                    "fins_y": [yb, -yb] if tb.twin_fins else [0.0]})
    else:
        out["booms"] = False
    return out


def boom_wetted_area(ac, pf_wing: Planform) -> tuple[float, float]:
    """(Smoc обеих балок, длина балки)."""
    if not is_twin_boom(ac):
        return 0.0, 0.0
    lay = layout(ac, pf_wing)
    d = ac.tail_booms.diameter_m
    L = lay["boom_length"]
    return 2 * math.pi * d * L * 0.97, L


def boom_sizing(ac, pf_wing: Planform, vd_kt: float, n_limit: float, ult: float = 1.5) -> dict:
    """Проектировочный расчёт хвостовых балок (тонкостенная труба)."""
    tb, ht, vt = ac.tail_booms, ac.htail, ac.vtail
    lay = layout(ac, pf_wing)
    hpf, vpf = lay["htail_pf"], lay["fin_pf"]
    qD = 0.5 * RHO0 * (vd_kt * KT) ** 2
    nb = 2
    # расчётные нагрузки на одну балку
    F_h = qD * ht.area * CL_TAIL / nb                   # ГО: резкое отклонение руля / порыв при VD
    F_v = qD * vt.area * CL_TAIL / nb                   # кили (или один киль на две балки)
    # массы оперения: по удельной массе крыла (0.6·m_крыла/S_крыла)
    st = ac.structure
    rho_a = 0.6 * (st.wing_mass if getattr(st, "wing_mass", 0) > 0 else 0.1 * ac.mass.oew) / ac.wing.area
    m_tail = rho_a * (ht.area + vt.area) / nb
    x0 = lay["x_boom_start"]
    l_h = lay["x_htail_le"] + 0.25 * hpf.cr - x0
    l_v = lay["x_fin_le"] + 0.25 * vpf.mac - x0
    h_cp = 0.42 * vpf.semi + 0.5 * tb.diameter_m        # высота центра давления киля над осью балки
    M_v = F_h * l_h + n_limit * m_tail * G0 * l_h       # вертикальный изгиб (аэро + инерция)
    M_l = F_v * l_v                                     # боковой изгиб
    T = F_v * h_cp                                      # кручение от киля
    r = tb.diameter_m / 2
    k = ult / (math.pi * r**2 * tb.sigma_allow)
    t_v = k * M_v
    t_l = k * math.sqrt(M_l**2 + 0.75 * T**2)
    # жёсткость: поворот ГО от прогиба балки при эксплуатационной нагрузке ≤ ROT_ALLOW
    E = tb.material_E
    t_rot = F_h * l_h**2 / (2 * E * math.pi * r**3 * math.radians(ROT_ALLOW_DEG))
    t = max(t_v, t_l, t_rot, tb.min_wall_m)
    drive = {t_v: "прочность (вертикальный изгиб)", t_l: "прочность (боковой изгиб, кручение)",
             t_rot: f"жёсткость (поворот ГО ≤ {ROT_ALLOW_DEG:.1f}°)", tb.min_wall_m: "мин. технологическая толщина"}[t]
    L = lay["boom_length"]
    m_boom = tb.material_density * math.pi * tb.diameter_m * t * L * 1.25     # +25 % законцовки, узлы
    I = math.pi * r**3 * t
    J = 2 * I
    EI = tb.material_E * I
    GJ = tb.material_E / 2.6 * J
    m_eff = m_tail + 0.236 * m_boom
    f_bend = math.sqrt(3 * EI / (L**3 * m_eff)) / (2 * math.pi)
    # кручение балки с оперением: момент инерции оперения относительно оси балки ~ m_tail·(h/2)²
    I_tail = m_tail * (0.45 * vpf.semi) ** 2 + m_tail * (0.25 * ac.tail_booms.spacing_m) ** 2
    f_tors = math.sqrt(GJ / L / max(I_tail, 1e-6)) / (2 * math.pi)
    defl = F_h * l_h**3 / (3 * EI)
    rot = math.degrees(F_h * l_h**2 / (2 * EI))
    twist = math.degrees(T * L / GJ)
    notes = []
    if f_bend < 5:
        notes.append(f"Низкая частота изгиба балки {f_bend:.1f} Гц — опасность флаттера «балка–оперение»")
    if t > 1.5 * max(t_v, t_l, tb.min_wall_m) and t == t_rot:
        notes.append(f"Стенка балки определяется жёсткостью, а не прочностью ({1e3 * t:.1f} мм против "
                     f"{1e3 * max(t_v, t_l):.1f} мм) — выгоднее увеличить диаметр балки")
    if t / r > 0.25:
        notes.append(f"Толстостенная балка (t/r = {t / r:.2f}) — увеличьте диаметр")
    if twist > 1.5:
        notes.append(f"Закрутка балки {twist:.1f}° от нагрузки на киль — увеличьте диаметр/стенку")
    return {"q_D_Pa": qD, "F_htail_per_boom_N": F_h, "F_fin_per_boom_N": F_v, "tail_mass_per_boom_kg": m_tail,
            "M_vertical_Nm": M_v, "M_lateral_Nm": M_l, "torque_Nm": T, "wall_m": t,
            "wall_required_m": max(t_v, t_l), "wall_stiffness_m": t_rot, "wall_driver": drive, "mass_per_boom_kg": m_boom, "mass_total_kg": nb * m_boom,
            "length_m": L, "EI_Nm2": EI, "GJ_Nm2": GJ, "f_bending_hz": f_bend, "f_torsion_hz": f_tors,
            "tip_deflection_m": defl, "htail_rotation_deg": rot, "boom_twist_deg": twist, "notes": notes}


def tail_arm_study(ac, aero, vn: dict, factors=None) -> dict:
    """Параметрическое исследование плеча оперения (htail.arm и vtail.arm масштабируются вместе)."""
    from .stability import static_stability
    factors = np.linspace(0.6, 1.6, 21) if factors is None else np.asarray(factors)
    base = static_stability(ac, aero)
    rows = []
    vd, nlim = vn["speeds_kt"]["VD"], vn["n_limit_pos"]
    for k in factors:
        a2 = copy.deepcopy(ac)
        a2.htail.arm *= float(k)
        a2.vtail.arm *= float(k)
        sb = static_stability(a2, aero)
        row = {"factor": float(k), "htail_arm_m": a2.htail.arm, "vtail_arm_m": a2.vtail.arm,
               "VH": sb["VH"], "VV": sb["VV"], "neutral_point_mac": sb["neutral_point_mac"],
               "static_margin_aft": sb["static_margin_aft"], "static_margin_fwd": sb["static_margin_fwd"],
               "htail_area_for_base_VH_m2": base["VH"] * ac.wing.area * aero.pf.mac / a2.htail.arm}
        if is_twin_boom(ac):
            bs = boom_sizing(a2, aero.pf, vd, nlim)
            sw, _ = boom_wetted_area(a2, aero.pf)
            row.update({"boom_mass_kg": bs["mass_total_kg"], "boom_length_m": bs["length_m"],
                        "boom_f_bending_hz": bs["f_bending_hz"], "boom_wetted_m2": sw})
        rows.append(row)
    return {"rows": rows, "current": {"htail_arm_m": ac.htail.arm, "vtail_arm_m": ac.vtail.arm,
                                      "VH": base["VH"], "VV": base["VV"],
                                      "static_margin_aft": base["static_margin_aft"]}}


def tail_analysis(ac, aero, vn: dict) -> dict:
    lay = layout(ac, aero.pf)
    res = {"configuration": ac.fuselage.tail_type, "htail_arm_m": ac.htail.arm, "vtail_arm_m": ac.vtail.arm,
           "x_ac_wing_m": lay["x_ac_wing"], "study": tail_arm_study(ac, aero, vn)}
    if lay["booms"]:
        tb = ac.tail_booms
        res["layout"] = {k: lay[k] for k in ("y_boom", "z_boom", "x_boom_start", "x_boom_end", "boom_length",
                                             "x_htail_le", "x_fin_le")}
        res["layout"].update({"spacing_m": tb.spacing_m, "diameter_m": tb.diameter_m,
                              "htail_span_m": lay["htail_pf"].b, "htail_chord_m": lay["htail_pf"].cr,
                              "fin_height_m": lay["fin_pf"].semi, "fin_root_chord_m": lay["fin_pf"].cr,
                              "twin_fins": tb.twin_fins})
        res["booms"] = boom_sizing(ac, aero.pf, vn["speeds_kt"]["VD"], vn["n_limit_pos"])
    return res
