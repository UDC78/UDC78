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
        # нестационарная внутренняя баллистика: уравнение газа в камере
        #   d(p·V)/dt = RT·(ρт·r·Sгор − p·Fкр/c*),  RT = (c*·Γ)²
        g_ = pr.gamma
        Gam = math.sqrt(g_) * (2 / (g_ + 1)) ** ((g_ + 1) / (2 * (g_ - 1)))
        RT = (pr.c_star * Gam) ** 2

        def geom(w):
            d = Di + 2 * w
            L = max(Ls - 2 * w * e, 0.0)
            Ab = N * (math.pi * d * L + e * 2 * math.pi / 4 * max(Do**2 - d**2, 0.0)) if w < web else 0.0
            Vg = N * math.pi / 4 * (Do**2 - d**2) * L if w < web else 0.0     # оставшееся топливо
            return Ab, Vg
        V_case = N * math.pi / 4 * Do**2 * Ls + motor.free_volume_l / 1000
        pc = max(motor.igniter_pressure_MPa * 1e6, pa)
        w = 0.0
        t_ = 0.0
        tt, FF, PP, MD, KN = [], [], [], [], []
        Ab0, _ = geom(0.0)
        p_eq0 = (pr.density * a_T * Ab0 * pr.c_star / At) ** (1 / (1 - pr.burn_n))
        tau0 = (V_case - vol) / (RT * At / pr.c_star)
        dt_ = max(min(tau0 / 6, 2e-3), 2e-5)
        while True:
            Ab, Vg = geom(w)
            Vf = V_case - Vg
            r = a_T * pc**pr.burn_n if Ab > 0 else 0.0
            gen = pr.density * r * Ab
            cf, pe = thrust_coefficient(max(pc, 1.01 * pa), pa, nz.expansion_ratio, pr.gamma)
            F_ = max(cf * nz.efficiency * pc * At, 0.0) if pc > 1.05 * pa else 0.0
            tt.append(t_)
            FF.append(F_)
            PP.append(pc)
            MD.append(gen)
            KN.append(Ab / At)
            if Ab == 0 and pc < 1.2 * pa or t_ > 60:
                break
            # полунеявный шаг по давлению (устойчив при малом τ)
            k_out = RT * At / pr.c_star / Vf
            src = RT * (pr.density - pc / RT) * r * Ab / Vf
            pc = (pc + dt_ * src) / (1 + dt_ * k_out)
            pc = max(pc, pa)
            w += r * dt_
            t_ += dt_
            if Ab > 0:
                dt_ = max(min((Vf / (RT * At / pr.c_star)) / 6, 2e-3), 2e-5)
        KN = [k for k in KN if k > 0] or [0.0]
        # эрозионное горение: отношение площадей канала и критики, массовый расход в канале
        A_port = math.pi * Di**2 / 4
        mdot_max = max(MD) if MD else 0.0
        G_max = mdot_max / A_port
        if A_port / At < 2.0:
            notes.append(f"Отношение площади канала к критике {A_port / At:.2f} < 2 — опасность эрозионного "
                         "горения и пика давления; увеличьте диаметр канала")
        if G_max > 700:
            notes.append(f"Массовая плотность потока в канале {G_max:.0f} кг/(м²·с) > 700 — возможен "
                         "эрозионный рост скорости горения")
        t = np.array(tt)
        F = np.array(FF)
        p = np.array(PP)
        pc_max = float(p.max())
        burning = np.array(MD) > 0
        i_eq = next((i for i, x in enumerate(PP) if x >= 0.9 * min(p_eq0, pc_max)), 0)
        i_end = int(np.nonzero(burning)[0].max())
        p_mean = float(np.mean(p[i_eq:i_end + 1]))
        cf_mean, pe = thrust_coefficient(p_mean, pa, nz.expansion_ratio, pr.gamma)
        if pe < 0.35 * pa:
            notes.append(f"Перерасширенное сопло: давление на срезе {pe / 1e3:.0f} кПа < 0.35·pa — возможен "
                         "отрыв потока в сопле; уменьшите степень расширения")
        eps_opt = optimal_expansion(p_mean, pa, pr.gamma)
        if pc_max > motor.case_mass_max_pressure_MPa * 1e6:
            notes.append(f"Давление в камере {pc_max / 1e6:.1f} МПа выше допустимого "
                         f"{motor.case_mass_max_pressure_MPa:.1f} МПа — увеличьте критическое сечение")
        if pc_max < 2e6:
            notes.append(f"Низкое давление в камере {pc_max / 1e6:.1f} МПа — неустойчивое горение "
                         "(обычно ≥ 3…4 МПа)")
        extra = {"port_throat_ratio": A_port / At, "port_mass_flux_max": G_max,
                 "ignition_rise_s": tt[i_eq], "tail_off_s": tt[-1] - tt[i_end],
                 "chamber_time_constant_ms": 1000 * tau0, "pc_max_MPa": pc_max / 1e6, "pc_mean_MPa": p_mean / 1e6,
                 "Kn_range": [float(min(KN)), float(max(KN))], "web_m": web, "grain_volume_l": 1000 * vol,
                 "expansion_optimal": eps_opt, "burn_rate_mm_s": 1000 * a_T * p_mean ** pr.burn_n,
                 "throat_area_mm2": At * 1e6, "cf_mean": cf_mean * nz.efficiency,
                 "progressivity": FF[i_end] / FF[i_eq] if FF[i_eq] > 0 else 1.0}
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
    if mode != "grain":
        t, F = _ramp(np.asarray(t, float), np.asarray(F, float), motor.ignition_delay_s)
    else:
        t, F = np.asarray(t, float), np.asarray(F, float)
        step = max(1, len(t) // 1500)          # прореживание для хранения
        keep = np.unique(np.r_[np.arange(0, len(t), step), len(t) - 1])
        t, F, p = t[keep], F[keep], p[keep]
    I = float(np.trapezoid(F, t))
    # расход пропорционален тяге (Isp постоянен по времени) — для массы по времени
    burned = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(t))]) / max(I, 1e-9)
    tb = float(t[-1])
    out = {"t": t, "F": F, "burned_fraction": burned, "p": p, "impulse_Ns": I, "burn_time_s": tb,
           "propellant_kg": mp, "F_max_N": float(F.max()), "F_mean_N": I / tb if tb > 0 else 0.0,
           "isp_s": I / (mp * G0) if mp > 0 else 0.0, "T_C": T_C, "notes": notes, **extra}
    return out


class BoosterSet:
    """Связка ускорителей: тяга, боковой (рысканья) момент от разнотяга, остаток топлива.

    scales — множители тяги каждого (0 — отказ), delays — задержки воспламенения, ys — положение
    по размаху (+ — правый борт).
    """

    def __init__(self, curve: dict, count: int, scale_F: float = 1.0, scale_t: float = 1.0,
                 scales=None, delays=None, ys=None):
        self.t = np.asarray(curve["t"]) * scale_t
        self.F1 = np.asarray(curve["F"]) * scale_F
        self.b = np.asarray(curve["burned_fraction"])
        self.mp1 = curve["propellant_kg"]
        self.n = count
        self.scales = list(scales) if scales is not None else [1.0] * count
        self.delays = list(delays) if delays is not None else [0.0] * count
        self.ys = list(ys) if ys is not None else [0.0] * count
        t_end = float(self.t[-1])
        working = [d for s_, d in zip(self.scales, self.delays) if s_ > 0]
        self.tb = (max(working) if working else 0.0) + t_end
        self._t_end = t_end

    def _one(self, t):
        if t < 0 or t > self._t_end:
            return 0.0
        return float(np.interp(t, self.t, self.F1))

    def each(self, t: float) -> list[float]:
        return [s_ * self._one(t - d) for s_, d in zip(self.scales, self.delays)]

    def __call__(self, t: float) -> float:
        return sum(self.each(t))

    def yaw_moment(self, t: float) -> float:
        """Момент рысканья от разнотяга (+ — нос вправо)."""
        return -sum(f * y for f, y in zip(self.each(t), self.ys))

    def propellant_left(self, t: float) -> float:
        left = 0.0
        for s_, d in zip(self.scales, self.delays):
            b = float(np.interp(t - d, self.t, self.b, left=0.0, right=1.0)) if s_ > 0 else 0.0
            left += self.mp1 * (1 - b)
        return left

    def burned(self, t: float) -> float:
        tot = self.mp1 * self.n
        return 1 - self.propellant_left(t) / tot if tot > 0 else 1.0


Thrust = BoosterSet
