"""Силовая установка: высотно-скоростные и дроссельные характеристики.

* turbofan      — ТРДД: T = T0·σ^n·(1 − k·M), TSFC = const (задаётся).
* afterburning  — ТРДДФ малой степени двухконтурности со смешением (Mattingly, Aircraft
                  Engine Design): режимы "max" (полный форсаж) и "mil" (максимал),
                  излом характеристики при θ0 = TR, TSFC(M, θ).
* propeller     — поршневой/ТВД: мощность по Гаггу–Феррару, КПД винта по скорости,
                  статическая тяга по импульсной теории.
"""
from __future__ import annotations

import math

from .atmosphere import P0, T0, isa
from .model import Aircraft, cruise_speed
from .units import G0


class Engine:
    def __init__(self, ac: Aircraft):
        self.ac = ac
        self.p = ac.propulsion

    # ------------------------------------------------------------------ ТРДДФ
    def _theta_delta(self, M, at):
        f = 1 + 0.2 * M * M
        return at.T / T0 * f, at.p / P0 * f**3.5

    def _lapse_ab(self, M, at, setting):
        th0, d0 = self._theta_delta(M, at)
        TR = self.p.throttle_ratio
        if setting == "max":
            a = d0 if th0 <= TR else d0 * (1 - 3.5 * (th0 - TR) / th0)
        else:
            k = self.p.dry_fraction
            a = k * d0 if th0 <= TR else k * d0 * (1 - 3.8 * (th0 - TR) / th0)
        return max(a, 0.0)

    def tsfc(self, V: float, h: float, setting: str = "mil") -> float:
        """Удельный расход, кг/(кгс·ч) ≡ 1/ч."""
        p = self.p
        at = isa(h)
        M = V / at.a
        if p.type == "afterburning":
            th = math.sqrt(at.T / T0)
            base = (1.6 + 0.27 * M) if setting == "max" else (0.9 + 0.30 * M)
            return base * th * p.tsfc_scale
        return p.tsfc_per_hour

    # ------------------------------------------------------------------ тяга
    def thrust(self, V: float, h: float, setting: str = "max") -> float:
        """Располагаемая тяга всех двигателей, Н. setting: max | mil (для не-форсажных одинаково)."""
        at = isa(h)
        p = self.p
        M = V / at.a
        if p.type == "afterburning":
            return p.engines * p.thrust_static_N * self._lapse_ab(M, at, setting)
        if p.type == "turbofan":
            t = p.thrust_static_N * at.sigma**p.lapse_exponent * max(1 - p.mach_lapse * M, 0.1)
            return p.engines * t
        P = self.shaft_power(h)
        A = math.pi * p.prop_diameter**2 / 4
        t_static = (2 * at.rho * A * (0.75 * P / p.engines) ** 2) ** (1 / 3) * p.engines
        return min(self.prop_eta(V) * P / max(V, 1.0), t_static)

    def static_thrust_sl(self) -> float:
        return self.thrust(0.0, 0.0, "max")

    def lapse(self, V, h, setting="max") -> float:
        return self.thrust(V, h, setting) / self.static_thrust_sl()

    def prop_eta(self, V: float) -> float:
        x = min(max(V, 1.0) / cruise_speed(self.ac), 1.0)
        return self.p.prop_efficiency * max(2 * x - x * x, 0.05)

    def shaft_power(self, h: float) -> float:
        s = isa(h).sigma
        return self.p.engines * self.p.power_kW * 1e3 * max(s - (1 - s) / 7.55, 0.0)

    # ------------------------------------------------------------------ расход
    def fuel_flow(self, T_req: float, V: float, h: float) -> float:
        """Расход топлива (кг/с) при потребной тяге T_req; для ТРДДФ режим выбирается автоматически."""
        p = self.p
        if p.type == "propeller":
            return p.bsfc_kg_per_kWh * (T_req * V / self.prop_eta(V)) / 3.6e6
        setting = "mil"
        if p.type == "afterburning" and T_req > self.thrust(V, h, "mil"):
            setting = "max"
        return self.tsfc(V, h, setting) / 3600 * T_req / G0

    def fuel_flow_setting(self, V, h, setting) -> float:
        """Расход на полном режиме (кг/с)."""
        if self.p.type == "propeller":
            return self.p.bsfc_kg_per_kWh * self.shaft_power(h) / 3.6e6
        return self.tsfc(V, h, setting) / 3600 * self.thrust(V, h, setting) / G0

    def deck(self, machs, alts, setting="max"):
        """Таблица высотно-скоростных характеристик."""
        rows = []
        for h in alts:
            a = isa(h).a
            for M in machs:
                T = self.thrust(M * a, h, setting)
                rows.append({"h_m": h, "mach": M, "thrust_N": T,
                             "tsfc": self.tsfc(M * a, h, setting) if self.p.type != "propeller" else None})
        return rows
