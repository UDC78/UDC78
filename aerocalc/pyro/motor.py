"""Пороховой ракетный двигатель стартового ускорителя: тяга по времени.

* simple — средняя тяга и время работы с профилем (равномерный / прогрессивный / дегрессивный);
* table — тяга по таблице (например, по стендовым испытаниям);
* grain — внутренняя баллистика: канальные шашки (BATES), закон горения r = a·pⁿ,
  квазистационарное давление p = (ρ·a·Sгор·c*/Fкр)^(1/(1−n)), коэффициент тяги сопла
  по изоэнтропическому расширению, температурная чувствительность a(T) = a·exp(σp·(T − Tref)).

Для simple/table влияние температуры заряда: тяга × k, время / k, k = exp(σp·ΔT/(1 − n)) —
импульс сохраняется.
"""
from __future__ import annotations

import math

import numpy as np

from ..atmosphere import isa
from ..units import G0


def _mach_from_area(eps: float, g: float) -> float:
    """Сверхзвуковое число Маха на срезе сопла по степени расширения."""
    if eps <= 1.0:
        return 1.0

    def ar(M):
        return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1)))
    lo, hi = 1.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ar(mid) < eps else (lo, mid)
    return 0.5 * (lo + hi)


def thrust_coefficient(pc: float, pa: float, eps: float, g: float) -> tuple[float, float]:
    """(CF, pe) идеального сопла."""
    Me = _mach_from_area(eps, g)
    pe = pc * (1 + (g - 1) / 2 * Me * Me) ** (-g / (g - 1))
    mom = math.sqrt(2 * g * g / (g - 1) * (2 / (g + 1)) ** ((g + 1) / (g - 1))
                    * max(1 - (pe / pc) ** ((g - 1) / g), 0.0))
    return mom + (pe - pa) / pc * eps, pe


def optimal_expansion(pc: float, pa: float, g: float) -> float:
    """Степень расширения, при которой pe = pa."""
    Me = math.sqrt(2 / (g - 1) * ((pc / pa) ** ((g - 1) / g) - 1))
    return (1 / Me) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * Me * Me)) ** ((g + 1) / (2 * (g - 1)))


def temp_factor(motor, T_C: float) -> float:
    pr = motor.propellant
    return math.exp(pr.temp_sensitivity * (T_C - pr.T_ref_C) / (1 - pr.burn_n))


def _ramp(t, F, delay, tail=0.05):
    """Нарастание тяги при воспламенении и спад после сгорания."""
    if delay > 0:
        t = np.concatenate([[0.0], t + delay])
        F = np.concatenate([[0.0], F])
    t = np.concatenate([t, [t[-1] + tail]])
    F = np.concatenate([F, [0.0]])
    return t, F


def motor_curve(motor, T_C: float = 15.0, altitude_m: float = 0.0) -> dict:
    """Кривая одного двигателя: t, F, расход, давление; суммарные характеристики."""
    mode = motor.mode
    pa = isa(altitude_m).p
    notes = []
    p = None
    if mode == "grain":
        pr, gr, nz = motor.propellant, motor.grain, motor.nozzle
        a_T = pr.burn_a * math.exp(pr.temp_sensitivity * (T_C - pr.T_ref_C))
        At = math.pi * nz.throat_diameter_m**2 / 4
        Do, Di, Ls, N = gr.outer_diameter_m, gr.inner_diameter_m, gr.segment_length_m, gr.segments
        e = 1.0 if gr.ends_burning else 0.0
        web = min((Do - Di) / 2, Ls / 2 if e else 1e9)
        vol = N * math.pi / 4 * (Do**2 - Di**2) * Ls
        mp = pr.density * vol
        ws = np.linspace(0, web, 400)
        tt, FF, PP, MD, KN = [0.0], [], [], [], []
        for i, w in enumerate(ws):
            d = Di + 2 * w
            L = max(Ls - 2 * w * e, 0.0)
            Ab = N * (math.pi * d * L + e * 2 * math.pi / 4 * max(Do**2 - d**2, 0.0))
            pc = (pr.density * a_T * Ab * pr.c_star / At) ** (1 / (1 - pr.burn_n))
            cf, pe = thrust_coefficient(pc, pa, nz.expansion_ratio, pr.gamma)
            r = a_T * pc**pr.burn_n
            FF.append(max(cf * nz.efficiency * pc * At, 0.0))
            PP.append(pc)
            MD.append(pr.density * r * Ab)
            KN.append(Ab / At)
            if i < len(ws) - 1:
                tt.append(tt[-1] + (ws[i + 1] - w) / r)
        t = np.array(tt)
        F = np.array(FF)
        p = np.array(PP)
        pc_max = float(p.max())
        cf_mean, pe = thrust_coefficient(float(np.mean(p)), pa, nz.expansion_ratio, pr.gamma)
        if pe < 0.35 * pa:
            notes.append(f"Перерасширенное сопло: давление на срезе {pe / 1e3:.0f} кПа < 0.35·pa — возможен "
                         "отрыв потока в сопле; уменьшите степень расширения")
        eps_opt = optimal_expansion(float(np.mean(p)), pa, pr.gamma)
        if pc_max > motor.case_mass_max_pressure_MPa * 1e6:
            notes.append(f"Давление в камере {pc_max / 1e6:.1f} МПа выше допустимого "
                         f"{motor.case_mass_max_pressure_MPa:.1f} МПа — увеличьте критическое сечение")
        if pc_max < 2e6:
            notes.append(f"Низкое давление в камере {pc_max / 1e6:.1f} МПа — неустойчивое горение "
                         "(обычно ≥ 3…4 МПа)")
        extra = {"pc_max_MPa": pc_max / 1e6, "pc_mean_MPa": float(np.mean(p)) / 1e6,
                 "Kn_range": [float(min(KN)), float(max(KN))], "web_m": web, "grain_volume_l": 1000 * vol,
                 "expansion_optimal": eps_opt, "burn_rate_mm_s": 1000 * a_T * float(np.mean(p)) ** pr.burn_n,
                 "throat_area_mm2": At * 1e6, "cf_mean": cf_mean * nz.efficiency,
                 "progressivity": FF[-1] / FF[0] if FF[0] > 0 else 1.0}
    else:
        k = temp_factor(motor, T_C)
        if mode == "table":
            arr = np.asarray(motor.table, float)
            t, F = arr[:, 0] / k, arr[:, 1] * k
            I0 = float(np.trapezoid(arr[:, 1], arr[:, 0]))
        else:
            tb = motor.burn_s / k
            t = np.linspace(0, tb, 61)
            x = t / tb
            shape = {"progressive": 0.6 + 0.8 * x, "regressive": 1.4 - 0.8 * x}.get(motor.profile, np.ones_like(x))
            F = motor.thrust_N * k * shape
            I0 = motor.thrust_N * motor.burn_s
        mp = motor.propellant_mass_kg if motor.propellant_mass_kg > 0 else I0 / (motor.isp_s * G0)
        MD = None
        extra = {}
    t0 = np.asarray(t, float)
    t, F = _ramp(t0, np.asarray(F, float), motor.ignition_delay_s)
    if p is not None:
        p = np.interp(t, t0 + max(motor.ignition_delay_s, 0.0), p, left=0.0, right=0.0)
    I = float(np.trapezoid(F, t))
    # расход пропорционален тяге (Isp постоянен по времени) — для массы по времени
    burned = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(t))]) / max(I, 1e-9)
    tb = float(t[-1])
    out = {"t": t, "F": F, "burned_fraction": burned, "p": p, "impulse_Ns": I, "burn_time_s": tb,
           "propellant_kg": mp, "F_max_N": float(F.max()), "F_mean_N": I / tb if tb > 0 else 0.0,
           "isp_s": I / (mp * G0) if mp > 0 else 0.0, "T_C": T_C, "notes": notes, **extra}
    return out


class Thrust:
    """Интерполяция кривой (всех двигателей) по времени."""

    def __init__(self, curve: dict, count: int, scale_F: float = 1.0, scale_t: float = 1.0):
        self.t = curve["t"] * scale_t
        self.F = curve["F"] * scale_F * count
        self.b = curve["burned_fraction"]
        self.tb = float(self.t[-1])

    def __call__(self, t: float) -> float:
        if t < 0 or t > self.tb:
            return 0.0
        return float(np.interp(t, self.t, self.F))

    def burned(self, t: float) -> float:
        return float(np.interp(t, self.t, self.b, left=0.0, right=1.0))
