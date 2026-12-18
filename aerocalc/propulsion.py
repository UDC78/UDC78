"""Силовая установка: высотно-скоростные и дроссельные характеристики.

* turbofan      — ТРДД: T = T0·σ^n·(1 − k·M), TSFC = const (задаётся).
* afterburning  — ТРДДФ малой степени двухконтурности со смешением (Mattingly, Aircraft
                  Engine Design): режимы "max" (полный форсаж) и "mil" (максимал),
                  излом характеристики при θ0 = TR, TSFC(M, θ).
* propeller     — ДВС (piston: Гагг–Феррар P/P0 = 1.132σ − 0.132, наддув до высоты границы) или
                  ТВД (turboprop: P ~ σ^0.7); винт — теория идеального пропеллера:
                  T·(V + vi) = Pэф, Pэф = P·[FM + (η − FM)·(1 − e^(−V/15))]: от качества винта на месте
                  к максимальному КПД в полёте (FM и η — без профильных и волновых потерь); профильная
                  мощность лопастей Pпр = B·½ρ·cx0·c·Ω·∫(Ω²r² + V²)·r·dr (c = chord_ratio·D) и волновые
                  потери при Mконца > 0.85 считаются явно — поэтому у винта есть оптимальный диаметр;
                  реактивный момент, коэффициенты CT, CP, J, Mконца.
"""
from __future__ import annotations

import math

from .atmosphere import P0, T0, isa
from .model import Aircraft
from .units import G0


V_BLEND = 15.0
TIP_MACH_CRIT = 0.85
ROOT_CUT = 0.2


def blade_losses(V: float, rho: float, D: float, rpm: float, blades: int = 2, a_snd: float = 340.3,
                 chord_ratio: float = 0.08, cd0: float = 0.010) -> tuple[float, float]:
    """(коэффициент волновых потерь k_M ≤ 1, профильная мощность одного винта, Вт)."""
    if rpm <= 0 or D <= 0:
        return 1.0, 0.0
    Om = rpm * 2 * math.pi / 60
    R = D / 2
    r0 = ROOT_CUT * R
    c = chord_ratio * D
    P_pr = blades * 0.5 * rho * cd0 * c * Om * (Om * Om * (R ** 4 - r0 ** 4) / 4 + V * V * (R * R - r0 * r0) / 2)
    m_tip = math.hypot(Om * R, V) / a_snd
    k_m = max(0.3, 1 - 1.2 * max(0.0, m_tip - TIP_MACH_CRIT))
    return k_m, P_pr


def _blend(V: float, fm: float, eta: float) -> float:
    return fm + (eta - fm) * (1 - math.exp(-max(V, 0.0) / V_BLEND))


def prop_thrust(V: float, rho: float, P: float, D: float, fm: float, eta: float, rpm: float = 0.0,
                blades: int = 2, a_snd: float = 340.3, chord_ratio: float = 0.08, cd0: float = 0.010) -> float:
    """Тяга одного винта (Н): идеальный пропеллер с индуктивными, профильными и волновыми потерями.
    rpm = 0 — без профильных и волновых потерь (они входят в FM и η)."""
    V = max(V, 0.0)
    k_m, P_pr = blade_losses(V, rho, D, rpm, blades, a_snd, chord_ratio, cd0)
    Pe = P * _blend(V, fm, eta) * k_m - P_pr
    if Pe <= 0 or D <= 0:
        return 0.0
    k = 2 * rho * math.pi * D * D / 4
    lo, hi = 0.0, (Pe * Pe * k) ** (1 / 3) * 1.01 + 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        vi = -V / 2 + math.sqrt(V * V / 4 + mid / k)
        lo, hi = (mid, hi) if mid * (V + vi) < Pe else (lo, mid)
    return lo


def power_lapse(kind: str, rho: float, supercharged: bool = False, rho_crit: float | None = None) -> float:
    sigma = rho / 1.225
    if kind == "turboprop":
        return sigma ** 0.7
    if supercharged and rho_crit is not None:
        return 1.0 if rho >= rho_crit else max(1.132 * sigma / (rho_crit / 1.225) - 0.132, 0.0)
    return max(1.132 * sigma - 0.132, 0.0)


def prop_power(T: float, V: float, rho: float, D: float, fm: float, eta: float, rpm: float = 0.0,
               blades: int = 2, a_snd: float = 340.3, chord_ratio: float = 0.08, cd0: float = 0.010) -> float:
    """Мощность на валу (Вт), потребная для тяги T одного винта (частичный режим)."""
    V = max(V, 0.0)
    k = 2 * rho * math.pi * D * D / 4
    vi = -V / 2 + math.sqrt(V * V / 4 + max(T, 0.0) / k)
    k_m, P_pr = blade_losses(V, rho, D, rpm, blades, a_snd, chord_ratio, cd0)
    return (max(T, 0.0) * (V + vi) + P_pr) / (_blend(V, fm, eta) * k_m)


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
        P1 = self.shaft_power(h) / p.engines
        return p.engines * prop_thrust(V, at.rho, P1, p.prop_diameter, p.figure_of_merit, p.prop_efficiency,
                                       **self._blade(h))

    def _blade(self, h: float) -> dict:
        p = self.p
        return {"rpm": p.prop_rpm, "blades": p.prop_blades, "a_snd": isa(h).a,
                "chord_ratio": p.prop_chord_ratio, "cd0": p.prop_cd0}

    def static_thrust_sl(self) -> float:
        return self.thrust(0.0, 0.0, "max")

    def lapse(self, V, h, setting="max") -> float:
        return self.thrust(V, h, setting) / self.static_thrust_sl()

    def prop_eta(self, V: float, h: float = 0.0, T: float | None = None) -> float:
        """КПД винта: на полном режиме (T = None) или при заданной тяге всех винтов (частичный режим)."""
        p = self.p
        V = max(V, 1.0)
        if T is None:
            P = self.shaft_power(h)
            return max(self.thrust(V, h) * V / P, 0.05) if P > 0 else p.prop_efficiency
        T1 = max(T, 0.0) / p.engines
        if T1 <= 0:
            return 0.05
        P1 = prop_power(T1, V, isa(h).rho, p.prop_diameter, p.figure_of_merit, p.prop_efficiency, **self._blade(h))
        return max(T1 * V / P1, 0.05)

    def shaft_power(self, h: float) -> float:
        p = self.p
        rc = isa(p.critical_altitude_m).rho if p.supercharged else None
        return p.engines * p.power_kW * 1e3 * power_lapse(p.engine_kind, isa(h).rho, p.supercharged, rc)

    def propeller_data(self, V_cruise: float, h_cruise: float, T_cruise: float | None = None) -> dict:
        """Характеристики винта: на месте у земли (взлётная мощность) и в крейсере (потребная тяга T_cruise
        — частичный режим; без неё — полный)."""
        p = self.p
        n = p.prop_rpm / 60
        D = p.prop_diameter
        out = {}
        for key, V, h in (("static", 0.0, 0.0), ("cruise", V_cruise, h_cruise)):
            at = isa(h)
            P1 = self.shaft_power(h) / p.engines
            T1 = self.thrust(V, h) / p.engines
            if key == "cruise" and T_cruise is not None and V > 0:
                T1 = min(T_cruise / p.engines, T1)
                P1 = T1 * V / self.prop_eta(V, h, T1 * p.engines)
            out[key] = {"V_ms": V, "h_m": h, "power_kW": P1 / 1e3, "thrust_N": T1,
                        "eta": T1 * V / P1 if V > 0 and P1 > 0 else 0.0,
                        "J": V / (n * D) if n > 0 else 0.0,
                        "CT": T1 / (at.rho * n * n * D ** 4) if n > 0 else 0.0,
                        "CP": P1 / (at.rho * n ** 3 * D ** 5) if n > 0 else 0.0,
                        "tip_mach": math.hypot(math.pi * D * n, V) / at.a,
                        "torque_Nm": P1 / (2 * math.pi * n) if n > 0 else 0.0,
                        "thrust_per_kW_N": T1 / (P1 / 1e3) if P1 > 0 else 0.0,
                        "profile_loss_kW": blade_losses(V, at.rho, D, p.prop_rpm, p.prop_blades, at.a,
                                                        p.prop_chord_ratio, p.prop_cd0)[1] / 1e3}
        T0 = out["static"]["thrust_N"]
        out.update({"kind": p.engine_kind, "placement": p.placement, "rotation": p.prop_rotation,
                    "blades": p.prop_blades, "diameter_m": D, "rpm": p.prop_rpm,
                    "disc_loading_N_m2": T0 / (math.pi * D * D / 4),
                    "power_loading_kg_kW": self.ac.mass.mtow / max(p.engines * p.power_kW, 1e-6),
                    "supercharged": p.supercharged})
        notes = []
        if out["cruise"]["tip_mach"] > 0.85:
            notes.append(f"Число Маха конца лопасти в крейсере {out['cruise']['tip_mach']:.2f} > 0.85 — "
                         "волновые потери КПД и шум; уменьшите обороты или диаметр винта")
        if out["static"]["tip_mach"] > 0.8:
            notes.append(f"Число Маха конца лопасти на месте {out['static']['tip_mach']:.2f} > 0.8 — шум на взлёте")
        out["notes"] = notes
        return out

    # ------------------------------------------------------------------ расход
    def fuel_flow(self, T_req: float, V: float, h: float) -> float:
        """Расход топлива (кг/с) при потребной тяге T_req; для ТРДДФ режим выбирается автоматически."""
        p = self.p
        if p.type == "propeller":
            return p.bsfc_kg_per_kWh * (T_req * V / self.prop_eta(V, h, T_req)) / 3.6e6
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
