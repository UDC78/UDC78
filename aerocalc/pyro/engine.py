"""Маршевый двигатель при пиростарте: линейная модель тяги или поршневой ДВС с воздушным винтом.

ДВС: мощность по плотности воздуха (Гагг–Феррар, P/P0 = 1.132·σ − 0.132; с наддувом — постоянна до
высоты границы). Винт — идеальный пропеллер (теория импульсов): T·(V + vi) = Pэф, vi — индуктивная
скорость, Pэф = P·[FM + (η − FM)·(1 − e^(−V/15))] — от качества винта на месте к КПД в полёте.
Реактивный момент Q = P/ω (крен против вращения винта), прирост скоростного напора в струе
Δq = T/Aдиска (обдув рулей у тянущего винта).
"""
from __future__ import annotations

import math

RHO0 = 1.225
V_BLEND = 15.0


class EngineModel:
    def __init__(self, cfg, rho: float, altitude_m: float, on: bool = True):
        self.cfg = cfg
        self.e = e = cfg.engine
        a = cfg.aircraft
        self.on = on
        self.rho = rho
        self.piston = e.type == "piston"
        if self.piston:
            sigma = rho / RHO0
            if e.supercharged and altitude_m <= e.critical_altitude_m:
                k = 1.0
            elif e.supercharged:
                from ..atmosphere import isa
                k = max(1.132 * sigma / (isa(e.critical_altitude_m).rho / RHO0) - 0.132, 0.0)
            else:
                k = max(1.132 * sigma - 0.132, 0.0)
            self.P = 1000 * e.power_kW * k
            self.A = math.pi * e.prop_diameter_m ** 2 / 4
            self.omega = e.rpm * 2 * math.pi / 60
            x = e.x_m if e.x_m != 0 else (0.45 if e.placement == "tractor" else -0.45) * a.length_m
            self.x, self.z = x, e.z_m
            self.tau = math.radians(e.thrust_angle_deg)
            cov = e.slipstream_coverage
            self.cov = (0.6 if e.placement == "tractor" else 0.0) if cov < 0 else cov
            import numpy as np
            self._V = np.linspace(0.0, 150.0, 301)
            self._T = np.array([self._thrust(v) for v in self._V])
            self._np = np
            self.T_static = float(self._T[0]) if on else 0.0
        else:
            self.P = 0.0
            self.A = 1.0
            self.omega = 1.0
            self.x = self.z = self.tau = 0.0
            self.cov = 0.0
            self.T_static = max(a.engine_thrust_static_N, 0.0) if on else 0.0

    # ------------------------------------------------------------ винт
    def _p_eff(self, V):
        e = self.e
        return self.P * (e.figure_of_merit + (e.prop_efficiency - e.figure_of_merit) * (1 - math.exp(-V / V_BLEND)))

    def _thrust(self, V):
        V = max(V, 0.0)
        Pe = self._p_eff(V)
        if Pe <= 0:
            return 0.0
        k = 2 * self.rho * self.A

        def f(T):
            vi = -V / 2 + math.sqrt(V * V / 4 + T / k)
            return T * (V + vi) - Pe
        hi = (Pe ** 2 * k) ** (1 / 3) * 1.01 + 1.0      # статическая тяга идеального винта
        lo = 0.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return lo

    def thrust(self, Va: float) -> float:
        if not self.on:
            return 0.0
        if self.piston:
            return float(self._np.interp(Va, self._V, self._T))
        a = self.cfg.aircraft
        return max(a.engine_thrust_static_N + a.engine_thrust_slope_Ns_m * Va, 0.0)

    def pitch_moment(self, T: float) -> float:
        """Момент тангажа от тяги (+ — кабрирует)."""
        if self.piston:
            return T * (self.x * math.sin(self.tau) - self.z * math.cos(self.tau))
        return T * self.cfg.aircraft.engine_offset_m

    def roll_moment(self) -> float:
        """Реактивный момент винта (+ — крен вправо). Винт по часовой (вид сзади) кренит влево."""
        if not (self.on and self.piston):
            return 0.0
        Q = self.P / self.omega
        return -Q if self.e.rotation == "right" else Q

    def slipstream_dq(self, T: float) -> float:
        """Прирост скоростного напора на рулях от струи винта."""
        return self.cov * T / self.A if self.piston and self.on else 0.0

    def summary(self, V_list=(0.0, 10.0, 20.0, 30.0, 40.0, 50.0)) -> dict:
        out = {"type": self.e.type, "placement": self.e.placement if self.piston else None,
               "T_static_N": self.T_static, "thrust_curve": [[v, self.thrust(v)] for v in V_list]}
        if self.piston:
            out.update({"power_kW": self.P / 1000, "power_ratio": self.P / (1000 * self.e.power_kW),
                        "torque_Nm": self.P / self.omega, "roll_moment_Nm": self.roll_moment(),
                        "x_m": self.x, "z_m": self.z, "disc_area_m2": self.A,
                        "tip_speed_ms": self.omega * self.e.prop_diameter_m / 2,
                        "slipstream_coverage": self.cov,
                        "slipstream_dq_static_Pa": self.slipstream_dq(self.T_static)})
        return out
