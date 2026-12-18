"""2D CFD: панельный метод Хесса–Смита (источники + вихрь постоянной интенсивности)
с поправкой Прандтля–Глауэрта–Кармана–Цзяня и оценкой профильного сопротивления.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import naca4


@dataclass
class AirfoilResult:
    alpha_deg: float
    cl: float
    cm_c4: float
    cd_profile: float
    x: np.ndarray
    cp: np.ndarray
    upper: np.ndarray       # маска панелей верхней поверхности
    cp_min: float
    mach_crit: float

    def to_dict(self):
        return {"alpha_deg": self.alpha_deg, "cl": self.cl, "cm_c4": self.cm_c4,
                "cd_profile": self.cd_profile, "cp_min": self.cp_min,
                "mach_crit": self.mach_crit}


def _influence(xn, yn):
    """Матрицы влияния источников и вихрей на нормальную и касательную скорость."""
    xc = 0.5 * (xn[:-1] + xn[1:])
    yc = 0.5 * (yn[:-1] + yn[1:])
    dx, dy = np.diff(xn), np.diff(yn)
    L = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    c, s = np.cos(th), np.sin(th)
    # координаты контрольных точек i в локальной системе панели j
    DX = xc[:, None] - xn[None, :-1]
    DY = yc[:, None] - yn[None, :-1]
    xp = DX * c[None, :] + DY * s[None, :]
    yp = -DX * s[None, :] + DY * c[None, :]
    r1 = np.hypot(xp, yp)
    r2 = np.hypot(xp - L[None, :], yp)
    beta = np.arctan2(yp, xp - L[None, :]) - np.arctan2(yp, xp)
    lnr = np.log(r1 / r2)
    n = len(L)
    idx = np.arange(n)
    beta[idx, idx] = math.pi
    lnr[idx, idx] = 0.0
    k = 1 / (2 * math.pi)
    us, vs = k * lnr, k * beta           # источник (локально)
    uv, vv = -k * beta, k * lnr          # вихрь (локально)

    def to_global(u, v):
        return u * c[None, :] - v * s[None, :], u * s[None, :] + v * c[None, :]

    usg, vsg = to_global(us, vs)
    uvg, vvg = to_global(uv, vv)
    nx, ny = -s, c                       # внешняя нормаль (обход по часовой)
    tx, ty = c, s
    An_s = usg * nx[:, None] + vsg * ny[:, None]
    At_s = usg * tx[:, None] + vsg * ty[:, None]
    An_v = (uvg * nx[:, None] + vvg * ny[:, None]).sum(1)
    At_v = (uvg * tx[:, None] + vvg * ty[:, None]).sum(1)
    return xc, yc, L, th, An_s, At_s, An_v, At_v


def solve_airfoil(code: str = "2412", alpha_deg: float = 0.0, n_panels: int = 160,
                  reynolds: float = 3e6, mach: float = 0.0) -> AirfoilResult:
    xn, yn = naca4(code, n_panels // 2)
    xc, yc, L, th, An_s, At_s, An_v, At_v = _influence(xn, yn)
    n = len(L)
    a = math.radians(alpha_deg)
    vinf = np.array([math.cos(a), math.sin(a)])
    nx, ny = -np.sin(th), np.cos(th)
    tx, ty = np.cos(th), np.sin(th)

    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[:n, :n] = An_s
    A[:n, n] = An_v
    rhs[:n] = -(vinf[0] * nx + vinf[1] * ny)
    # условие Кутты: Vt(первая панель) + Vt(последняя панель) = 0
    A[n, :n] = At_s[0] + At_s[-1]
    A[n, n] = At_v[0] + At_v[-1]
    rhs[n] = -(vinf @ np.array([tx[0], ty[0]]) + vinf @ np.array([tx[-1], ty[-1]]))
    sol = np.linalg.solve(A, rhs)
    sigma, gamma = sol[:n], sol[n]
    vt = At_s @ sigma + gamma * At_v + vinf[0] * tx + vinf[1] * ty
    cp0 = 1 - vt**2

    # поправка на сжимаемость Кармана–Цзяня
    if mach > 0.05:
        b = math.sqrt(1 - mach**2)
        cp = cp0 / (b + mach**2 / (1 + b) * cp0 / 2)
    else:
        cp = cp0

    fx = -(cp * nx * L).sum()
    fy = -(cp * ny * L).sum()
    cl = -fx * math.sin(a) + fy * math.cos(a)
    cm = ((xc - 0.25) * (cp * ny * L) - yc * (cp * nx * L)).sum()   # + = кабрирование (по часовой)

    # профильное сопротивление: турбулентная пластина × форм-фактор (Хёрнер)
    t = float(yn.max() - yn.min())
    cf = 0.455 / math.log10(max(reynolds, 1e5)) ** 2.58
    cd = 2 * cf * (1 + 2 * t + 60 * t**4) * (1 + 0.1 * cl**2)

    upper = np.arange(n) >= n // 2
    cpmin = float(cp0.min())
    return AirfoilResult(alpha_deg, float(cl), float(cm), float(cd), xc, cp, upper,
                         float(cp.min()), critical_mach(cpmin))


def _solve_raw(code: str, alpha_deg: float, n_panels: int = 160):
    """Нескоростная (несжимаемая) задача: интенсивности источников σ и вихря γ, Vt на панелях."""
    xn, yn = naca4(code, n_panels // 2)
    xc, yc, L, th, An_s, At_s, An_v, At_v = _influence(xn, yn)
    n = len(L)
    a = math.radians(alpha_deg)
    vinf = np.array([math.cos(a), math.sin(a)])
    nx, ny = -np.sin(th), np.cos(th)
    tx, ty = np.cos(th), np.sin(th)
    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[:n, :n] = An_s
    A[:n, n] = An_v
    rhs[:n] = -(vinf[0] * nx + vinf[1] * ny)
    A[n, :n] = At_s[0] + At_s[-1]
    A[n, n] = At_v[0] + At_v[-1]
    rhs[n] = -(vinf @ np.array([tx[0], ty[0]]) + vinf @ np.array([tx[-1], ty[-1]]))
    sol = np.linalg.solve(A, rhs)
    sigma, gamma = sol[:n], sol[n]
    vt = At_s @ sigma + gamma * At_v + vinf[0] * tx + vinf[1] * ty
    return {"xn": xn, "yn": yn, "xc": xc, "yc": yc, "L": L, "sigma": sigma, "gamma": gamma, "vt": vt,
            "upper": np.arange(n) >= n // 2}


def airfoil_basis(code: str, n_panels: int = 160) -> dict:
    """Базисные решения при V∞ = (1,0) и (0,1): по линейности Vt(α) = cosα·Vt0 + sinα·Vt90,
    cl(α) = cosα·cl0 + sinα·cl90, где cl = −2γ·(периметр)/c (γ < 0 при положительной подъёмной силе)."""
    r0, r90 = _solve_raw(code, 0.0, n_panels), _solve_raw(code, 90.0, n_panels)
    per = float(r0["L"].sum())
    return {"xc": r0["xc"], "upper": r0["upper"], "vt0": r0["vt"], "vt90": r90["vt"],
            "cl0": -2 * r0["gamma"] * per, "cl90": -2 * r90["gamma"] * per}


def alpha_for_cl(basis: dict, cl):
    """Угол атаки (рад), при котором 2D профиль даёт заданный cl (может быть массивом)."""
    R = math.hypot(basis["cl0"], basis["cl90"])
    phi = math.atan2(basis["cl0"], basis["cl90"])
    return np.arcsin(np.clip(np.asarray(cl, float) / R, -0.99, 0.99)) - phi


def karman_tsien(cp0, mach: float):
    if mach <= 0.05:
        return cp0
    b = math.sqrt(1 - min(mach, 0.95) ** 2)
    return cp0 / (b + mach**2 / (1 + b) * cp0 / 2)


def flow_field(code: str, alpha_deg: float, x, y, n_panels: int = 160):
    """Поле скоростей вокруг профиля (u, v, Cp) в точках (x, y); внутри профиля — NaN."""
    r = _solve_raw(code, alpha_deg, n_panels)
    xn, yn = r["xn"], r["yn"]
    X, Y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    dx, dy = np.diff(xn), np.diff(yn)
    Lp = np.hypot(dx, dy)
    c, s = dx / Lp, dy / Lp
    DX = X[:, None] - xn[None, :-1]
    DY = Y[:, None] - yn[None, :-1]
    xp = DX * c + DY * s
    yp = -DX * s + DY * c
    r1 = np.hypot(xp, yp)
    r2 = np.hypot(xp - Lp, yp)
    beta = np.arctan2(yp, xp - Lp) - np.arctan2(yp, xp)
    lnr = np.log(np.maximum(r1, 1e-12) / np.maximum(r2, 1e-12))
    k = 1 / (2 * math.pi)
    us, vs = k * lnr, k * beta
    uv, vv = -k * beta, k * lnr
    a = math.radians(alpha_deg)
    ul = us * r["sigma"] + uv * r["gamma"]
    vl = vs * r["sigma"] + vv * r["gamma"]
    U = math.cos(a) + (ul * c - vl * s).sum(1)
    V = math.sin(a) + (ul * s + vl * c).sum(1)
    # точки внутри контура (чётность пересечений)
    inside = np.zeros(len(X), bool)
    Yt = Y + 1.234e-9                                        # обход вырожденных случаев (узел на луче)
    for i in range(len(xn) - 1):
        x1, y1, x2, y2 = xn[i], yn[i], xn[i + 1], yn[i + 1]
        cond = (y1 > Yt) != (y2 > Yt)
        xi = x1 + (Yt - y1) * (x2 - x1) / np.where(y2 != y1, y2 - y1, 1e-12)
        inside ^= cond & (X < xi)
    U[inside] = np.nan
    V[inside] = np.nan
    shape = np.shape(x)
    cp = 1 - (U**2 + V**2)
    return U.reshape(shape), V.reshape(shape), cp.reshape(shape), (xn, yn)


def critical_mach(cp0_min: float) -> float:
    """Критическое число Маха по Cp_min несжимаемого течения (Карман–Цзянь)."""
    if cp0_min >= 0:
        return 1.0

    def cp_star(m):
        return 2 / (1.4 * m**2) * (((2 + 0.4 * m**2) / 2.4) ** 3.5 - 1)

    def cp_kt(m):
        b = math.sqrt(1 - m**2)
        return cp0_min / (b + m**2 / (1 + b) * cp0_min / 2)

    lo, hi = 0.05, 0.999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if cp_kt(mid) < cp_star(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def polar(code: str, alphas, reynolds=3e6, mach=0.0, n_panels=160):
    """Поляра профиля (невязкая линейная часть). Возвращает dict списков."""
    rows = [solve_airfoil(code, a, n_panels, reynolds, mach) for a in alphas]
    cl = np.array([r.cl for r in rows])
    al = np.radians(np.asarray(alphas, float))
    slope, icpt = np.polyfit(al, cl, 1)
    return {"alpha_deg": list(map(float, alphas)), "cl": cl.tolist(),
            "cd": [r.cd_profile for r in rows], "cm": [r.cm_c4 for r in rows],
            "cl_alpha_per_rad": float(slope), "alpha0_deg": float(-math.degrees(icpt / slope))}
