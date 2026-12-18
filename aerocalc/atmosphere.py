"""Международная стандартная атмосфера (ISA / ГОСТ 4401-81), 0…32 км, с отклонением ΔT."""
from __future__ import annotations

import math
from dataclasses import dataclass

R_AIR = 287.05287
GAMMA = 1.4
G0 = 9.80665
T0, P0, RHO0 = 288.15, 101325.0, 1.225
A0 = math.sqrt(GAMMA * R_AIR * T0)

# (база высоты м, T базы K, p базы Па, градиент K/м)
_LAYERS = [
    (0.0, 288.15, 101325.0, -0.0065),
    (11000.0, 216.65, 22632.06, 0.0),
    (20000.0, 216.65, 5474.889, 0.001),
    (32000.0, 228.65, 868.0187, 0.0028),
]


@dataclass(frozen=True)
class Atmos:
    h: float
    T: float
    p: float
    rho: float
    a: float
    mu: float

    @property
    def sigma(self) -> float:
        return self.rho / RHO0

    @property
    def delta(self) -> float:
        return self.p / P0

    @property
    def theta(self) -> float:
        return self.T / T0

    @property
    def nu(self) -> float:
        return self.mu / self.rho


def isa(h: float, dT: float = 0.0) -> Atmos:
    """Параметры атмосферы на геопотенциальной высоте h [м]."""
    h = max(min(float(h), 47000.0), -1000.0)
    base = _LAYERS[0]
    for layer in _LAYERS:
        if h >= layer[0]:
            base = layer
    hb, Tb, pb, L = base
    T_std = Tb + L * (h - hb)
    if L == 0.0:
        p = pb * math.exp(-G0 * (h - hb) / (R_AIR * Tb))
    else:
        p = pb * (T_std / Tb) ** (-G0 / (L * R_AIR))
    T = T_std + dT
    rho = p / (R_AIR * T)
    a = math.sqrt(GAMMA * R_AIR * T)
    mu = 1.458e-6 * T ** 1.5 / (T + 110.4)  # Сазерленд
    return Atmos(h, T, p, rho, a, mu)


def tas_from_eas(eas: float, h: float) -> float:
    return eas / math.sqrt(isa(h).sigma)


def eas_from_tas(tas: float, h: float) -> float:
    return tas * math.sqrt(isa(h).sigma)


def cas_from_tas(tas: float, h: float) -> float:
    """Приборная (калиброванная) скорость с учётом сжимаемости."""
    at = isa(h)
    qc = at.p * ((1 + 0.2 * (tas / at.a) ** 2) ** 3.5 - 1)
    return A0 * math.sqrt(5 * ((qc / P0 + 1) ** (2 / 7) - 1))
