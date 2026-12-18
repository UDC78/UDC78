"""Геометрия: профили (NACA 4/5, база, файлы .dat — см. airfoils.py), планформа крыла, поверхность для CAD/CFD."""
from __future__ import annotations

import math

import numpy as np


def _naca_params(code: str):
    code = code.strip().upper().replace("NACA", "").strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"ожидался профиль NACA 4-digit, получено '{code}'")
    return int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0


def naca4_camber(code: str, x: np.ndarray):
    """Средняя линия z_c(x) и её наклон dz/dx — для любого профиля (NACA 4/5, база, файл .dat)."""
    from .airfoils import get_airfoil
    return get_airfoil(code).camber(x)


def naca4(code: str, n: int = 80):
    """Замкнутый контур профиля (хорда = 1), обход: задняя кромка → нижняя поверхность → носок →
    верхняя → задняя кромка; (x, y) длиной 2n+1. Любой профиль (NACA 4/5, база, файл .dat)."""
    from .airfoils import get_airfoil
    return get_airfoil(code).coords(n)


airfoil_camber = naca4_camber
airfoil_coords = naca4


def zero_lift_angle(code: str) -> float:
    """Угол нулевой подъёмной силы по теории тонкого профиля, рад."""
    th = np.linspace(0, math.pi, 2001)
    x = 0.5 * (1 - np.cos(th))
    _, dz = naca4_camber(code, x)
    return float(-np.trapezoid(dz * (np.cos(th) - 1), th) / math.pi)


class Planform:
    """Трапециевидное крыло (обе консоли)."""

    def __init__(self, area, span, taper, sweep_c4_deg, dihedral_deg=0.0, twist_tip_deg=0.0,
                 x_le_root=0.0):
        self.S, self.b, self.taper = area, span, taper
        self.cr = 2 * area / (span * (1 + taper))
        self.ct = taper * self.cr
        self.AR = span**2 / area
        self.semi = span / 2
        self.tan_c4 = math.tan(math.radians(sweep_c4_deg))
        self.tan_le = self.tan_c4 + (self.cr - self.ct) / (2 * span)
        self.dihedral = math.radians(dihedral_deg)
        self.twist_tip = math.radians(twist_tip_deg)
        self.x_le_root = x_le_root
        lam = taper
        self.mac = 2 / 3 * self.cr * (1 + lam + lam**2) / (1 + lam)
        self.y_mac = span / 6 * (1 + 2 * lam) / (1 + lam)
        self.x_le_mac = x_le_root + self.y_mac * self.tan_le
        self.x_ac = self.x_le_mac + 0.25 * self.mac      # аэродинамический фокус крыла

    @classmethod
    def from_wing(cls, w):
        return cls(w.area, w.span, w.taper, w.sweep_c4_deg, w.dihedral_deg, w.twist_tip_deg,
                   w.x_le_root)

    def sweep(self, frac: float) -> float:
        """Угол стреловидности по линии frac хорды, рад."""
        return math.atan(self.tan_le - frac * (self.cr - self.ct) / self.semi)

    def chord(self, y):
        return self.cr - (self.cr - self.ct) * np.abs(y) / self.semi

    def x_le(self, y):
        return self.x_le_root + np.abs(y) * self.tan_le

    def twist(self, y):
        return self.twist_tip * np.abs(y) / self.semi


def wing_sections(pf: Planform, code: str, n_sections: int = 12, n_af: int = 60,
                  incidence_deg: float = 0.0):
    """Сечения полуконсоли (y ≥ 0) в 3D: список массивов (N,3). Ось x — назад, y — вправо, z — вверх."""
    xa, za = naca4(code, n_af)
    secs = []
    for y in np.linspace(0.0, pf.semi, n_sections):
        c = pf.chord(y)
        tw = -(pf.twist(y) + math.radians(incidence_deg))   # поворот вокруг 1/4 хорды
        xs, zs = (xa - 0.25) * c, za * c
        xr = xs * math.cos(tw) - zs * math.sin(tw)
        zr = xs * math.sin(tw) + zs * math.cos(tw)
        x = pf.x_le(y) + 0.25 * c + xr
        z = zr + y * math.tan(pf.dihedral)
        secs.append(np.column_stack([x, np.full_like(x, y), z]))
    return secs
