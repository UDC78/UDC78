"""3D CFD: метод дискретных вихрей (Vortex Lattice Method, подковообразные вихри).

Даёт распределение циркуляции по размаху, CLα, α0, индуцированное сопротивление
(плоскость Треффца), коэффициент Освальда, а также используется для анализа
начала срыва по размаху (метод критического сечения).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import Planform, naca4_camber

FOUR_PI = 4 * math.pi


def _segment_velocity(P, A, B, core=1e-8):
    """Скорость, индуцируемая отрезками A→B единичной циркуляции в точках P (Био–Савар)."""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    cr = np.cross(r1, r2)
    cr2 = (cr**2).sum(-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    dot = (r0 * (r1 / n1[..., None] - r2 / n2[..., None])).sum(-1)
    scale = (r0**2).sum(-1) * core
    k = np.where(cr2 > scale, dot / (FOUR_PI * np.maximum(cr2, 1e-300)), 0.0)
    return cr * k[..., None]


@dataclass
class VLMResult:
    alpha_deg: float
    CL: float
    CDi: float
    e: float
    y: np.ndarray          # центры полос
    chord: np.ndarray
    cl: np.ndarray         # местный cl
    gamma: np.ndarray      # Γ/V по полосам


class VLM:
    def __init__(self, pf: Planform, airfoil: str = "0012", n_span: int = 40, n_chord: int = 4,
                 incidence_deg: float = 0.0, dalpha0_deg: float = 0.0):
        self.pf = pf
        self.ns, self.nc = 2 * (n_span // 2), n_chord
        th = np.linspace(0, math.pi, self.ns + 1)                  # косинусное сгущение к концам
        ye = -np.cos(th) * pf.semi
        self.y_edges = ye
        yc = -np.cos(0.5 * (th[:-1] + th[1:])) * pf.semi           # «полуокружностное» размещение
        self.y_strip = yc
        self.dy = np.diff(ye)
        self.c_strip = pf.chord(yc)
        A, B, CP, slope = [], [], [], []
        far = 50 * pf.b
        for j in range(self.ns):
            ya, yb = ye[j], ye[j + 1]
            ca, cb = pf.chord(ya), pf.chord(yb)
            for i in range(n_chord):
                f0 = i / n_chord
                fv, fc = f0 + 0.25 / n_chord, f0 + 0.75 / n_chord
                A.append([pf.x_le(ya) + fv * ca, ya, 0.0])
                B.append([pf.x_le(yb) + fv * cb, yb, 0.0])
                ym = yc[j]
                CP.append([pf.x_le(ym) + fc * pf.chord(ym), ym, 0.0])
                _, dz = naca4_camber(airfoil, np.array([fc]))
                slope.append(float(dz[0]))
        A, B, CP = map(np.array, (A, B, CP))
        Af, Bf = A.copy(), B.copy()
        Af[:, 0] += far
        Bf[:, 0] += far
        # подкова: Af→A, A→B, B→Bf; берём только w-компоненту (плоская схема)
        w = (_segment_velocity(CP, Af, A) + _segment_velocity(CP, A, B)
             + _segment_velocity(CP, B, Bf))[..., 2]
        self.AIC = w
        self.CP = CP
        twist = np.repeat(pf.twist(yc), n_chord)
        # местный геометрический угол: установка + крутка − наклон средней линии + механизация
        self.theta = (math.radians(incidence_deg) + twist - np.arctan(slope)
                      - math.radians(dalpha0_deg))
        self._lu = np.linalg.inv(self.AIC)

    def solve(self, alpha_deg: float) -> VLMResult:
        a = math.radians(alpha_deg)
        rhs = -np.sin(a + self.theta)          # V∞ = 1
        G = self._lu @ rhs
        Gs = G.reshape(self.ns, self.nc).sum(1)            # Γ полосы
        S = self.pf.S
        CL = 2 * float((Gs * self.dy).sum()) / S
        # плоскость Треффца
        gam_edges = np.concatenate([[-Gs[0]], Gs[:-1] - Gs[1:], [Gs[-1]]])
        dyc = self.y_strip[:, None] - self.y_edges[None, :]
        wT = (gam_edges[None, :] / (2 * math.pi * dyc)).sum(1)
        CDi = float(-(Gs * wT * self.dy).sum()) / S
        e = CL**2 / (math.pi * self.pf.AR * CDi) if CDi > 1e-12 else 1.0
        cl = 2 * Gs / self.c_strip
        return VLMResult(alpha_deg, CL, CDi, e, self.y_strip, self.c_strip, cl, Gs)

    def lift_slope(self):
        r0, r1 = self.solve(0.0), self.solve(1.0)
        cla = (r1.CL - r0.CL) / math.radians(1.0)
        return cla, -r0.CL / cla, r0, r1

    def stall_onset(self, clmax_local: np.ndarray):
        """Метод критического сечения: α и CL, при которых первая полоса достигает cl_max."""
        _, _, r0, r1 = self.lift_slope()
        dcl = (r1.cl - r0.cl) / 1.0             # на градус
        a_i = (clmax_local - r0.cl) / np.where(dcl > 1e-9, dcl, 1e-9)
        k = int(np.argmin(a_i))
        a_st = float(a_i[k])
        res = self.solve(a_st)
        return {"alpha_deg": a_st, "CL": res.CL, "y_onset": float(abs(self.y_strip[k])),
                "eta_onset": float(abs(self.y_strip[k]) / self.pf.semi), "result": res,
                "alpha_strips_deg": a_i}
