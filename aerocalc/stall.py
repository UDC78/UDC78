"""Режимы сваливания: кривые CL(α) по конфигурациям, начало срыва по размаху
(метод критического сечения по VLM), распространение срыва, качественная оценка
характера сваливания (концевой срыв, глубокий срыв Т-оперения, предупреждение)."""
from __future__ import annotations

import math

import numpy as np

from .aerodynamics import CONFIGS, Aerodynamics
from .atmosphere import isa
from .model import Aircraft
from .units import KT


def analyze_stall(ac: Aircraft, aero: Aerodynamics, perf) -> dict:
    w = ac.wing
    vlm = aero.vlm
    pf = aero.pf
    # местный cl_max с учётом числа Рейнольдса сечения (cl_max ~ Re^0.1)
    vs = perf.v_stall(ac.mass.mtow)
    at = isa(0.0)
    re = at.rho * vs * vlm.c_strip / at.mu
    re_mac = at.rho * vs * pf.mac / at.mu
    clmax_loc = w.airfoil_clmax * (re / re_mac) ** 0.1
    onset = vlm.stall_onset(clmax_loc)
    a_i = onset["alpha_strips_deg"]
    a0 = onset["alpha_deg"]
    prog = []
    for da in (0, 1, 2, 3, 4, 6):
        frac = float((a_i <= a0 + da).mean())
        prog.append({"alpha_deg": a0 + da, "stalled_span_fraction": frac})
    res = onset["result"]
    half = vlm.y_strip >= 0
    eta = onset["eta_onset"]
    if eta < 0.35:
        pattern, verdict = "корневой", "благоприятный: элероны сохраняют эффективность, есть тряска-предупреждение"
    elif eta < 0.65:
        pattern, verdict = "средняя часть размаха", "приемлемый"
    else:
        pattern, verdict = ("концевой", "неблагоприятный: риск сваливания на крыло и входа в штопор. "
                            "Рекомендуется увеличить крутку, установить предкрылки/срывные клинья")
    warnings = []
    if ac.fuselage.tail_type.upper() == "T":
        warnings.append("Т-образное оперение: риск глубокого срыва (затенение ГО следом крыла "
                        "при больших α) — требуется толкатель штурвала / проверка в АДТ и CFD")
    if w.sweep_c4_deg > 20 and pf.AR > 6:
        warnings.append("Стреловидное крыло большого удлинения: склонность к подхвату (pitch-up) "
                        "при концевом срыве")
    if perf.v_speeds()["VSW_stall_warning"] < 1.05 * perf.v_speeds()["VS1_clean"]:
        warnings.append("Запас предупреждения о сваливании < 5 %")

    curves = {}
    for cfg in CONFIGS:
        al, cl = aero.lift_curve(cfg)
        curves[cfg] = {"alpha_deg": al.tolist(), "CL": cl.tolist()}

    return {
        "critical_section": {
            "alpha_onset_deg": a0, "CL_wing_onset": onset["CL"],
            "eta_onset": eta, "y_onset_m": onset["y_onset"], "pattern": pattern,
            "verdict": verdict,
            "CLmax_wing_vlm": onset["CL"], "CLmax_wing_empirical": aero.clmax("clean"),
        },
        "spanwise": {
            "y_m": vlm.y_strip[half].tolist(), "cl": res.cl[half].tolist(),
            "clmax_local": clmax_loc[half].tolist(),
            "cl_ratio": (res.cl[half] / clmax_loc[half]).tolist(),
        },
        "progression": prog,
        "lift_curves": curves,
        "warnings": warnings,
        "stall_speed_vs_altitude": [
            {"h_m": h, "vs_tas_kt": perf.v_stall(ac.mass.mtow, h) / KT,
             "vs_eas_kt": perf.v_stall(ac.mass.mtow, h) * math.sqrt(isa(h).sigma) / KT}
            for h in np.arange(0, ac.operations.cruise_altitude_m + 1, 1000.0)
        ],
    }
