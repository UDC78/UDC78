"""Вязкие поляры профиля: нейросетевая модель NeuralFoil (P. Sharpe, MIT License), обученная на XFOIL.

Перенос вычислительного ядра NeuralFoil 0.3 на чистый numpy (без aerosandbox): профиль
аппроксимируется CST-параметрами Кульфан (8 весов на поверхность, модификация носка, толщина задней
кромки), затем сеть даёт Cl, Cd, Cm, точки перехода и достоверность расчёта для угла атаки, числа
Рейнольдса и Ncrit (метод e^N, как в XFOIL). Веса сети — aerocalc/data/neuralfoil (см. LICENSE.txt).

Результаты соответствуют XFOIL (на котором построены поляры airfoiltools.com) с погрешностью
нейросетевой аппроксимации; при достоверности < 0.7 точка вне области обучения.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parent / "data" / "neuralfoil"
N_BL = 32


@lru_cache(maxsize=1)
def _net() -> tuple[list, dict]:
    p = dict(np.load(WEIGHTS / "nn-xlarge.npz"))
    idx = sorted({int(k.split(".")[1]) for k in p})
    layers = [(p[f"net.{i}.weight"], p[f"net.{i}.bias"]) for i in idx]
    d = dict(np.load(WEIGHTS / "scaled_input_distribution.npz"))
    return layers, d


def _swish(x):
    return x / (1 + np.exp(-np.clip(x, -500, 500)))


def _forward(x: np.ndarray) -> np.ndarray:
    layers, d = _net()
    h = x.T
    for k, (w, b) in enumerate(layers):
        h = w @ h + b[:, None]
        if k < len(layers) - 1:
            h = _swish(h)
    y = h.T
    mean = d["mean_inputs_scaled"][None, :]
    dx = x - mean
    md = np.sum(dx @ d["inv_cov_inputs_scaled"] * dx, axis=1)
    y[:, 0] -= md / (2 * len(d["mean_inputs_scaled"]))
    return y


def kulfan_parameters(xy: np.ndarray, n_weights: int = 8) -> dict:
    """CST-параметры (Кульфан, с модификацией носка) по координатам Selig нормированного профиля:
    от задней кромки по верхней поверхности к носку и по нижней обратно (метод наименьших квадратов)."""
    x, y = xy[:, 0], xy[:, 1]
    i_le = int(np.argmin(x))
    is_up = np.arange(len(x)) <= i_le
    C = np.clip(x, 0, None) ** 0.5 * np.clip(1 - x, 0, None) ** 1.0
    N = n_weights - 1
    K = np.array([math.comb(N, i) for i in range(N + 1)], float)
    i = np.arange(N + 1)[:, None]
    S = K[:, None] * x[None, :] ** i * (1 - x[None, :]) ** (N - i)        # (n_weights, n_pts)
    CS = (C[None, :] * S).T
    le = x * np.maximum(1 - x, 0) ** (n_weights + 0.5)
    te = np.where(is_up, x / 2, -x / 2)
    A = np.hstack([np.where(is_up[:, None], 0, CS), np.where(is_up[:, None], CS, 0), le[:, None], te[:, None]])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    if sol[-1] < 0:
        sol = np.r_[np.linalg.lstsq(A[:, :-1], y, rcond=None)[0], 0.0]
    return {"lower_weights": sol[:n_weights], "upper_weights": sol[n_weights:2 * n_weights],
            "leading_edge_weight": float(sol[-2]), "TE_thickness": float(sol[-1])}


def kulfan_coordinates(kp: dict, n: int = 100) -> np.ndarray:
    """Координаты Selig по CST-параметрам (для проверки аппроксимации)."""
    x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    C = x ** 0.5 * (1 - x)

    def shape(w):
        N = len(w) - 1
        return C * sum(w[i] * math.comb(N, i) * x ** i * (1 - x) ** (N - i) for i in range(N + 1))
    yl = shape(kp["lower_weights"]) - x * kp["TE_thickness"] / 2 + kp["leading_edge_weight"] * x * (1 - x) ** 8.5
    yu = shape(kp["upper_weights"]) + x * kp["TE_thickness"] / 2 + kp["leading_edge_weight"] * x * (1 - x) ** 8.5
    return np.column_stack([np.r_[x[::-1], x[1:]], np.r_[yu[::-1], yl[1:]]])


def aero_from_kulfan(kp: dict, alpha_deg, re, n_crit: float = 9.0, xtr_upper: float = 1.0,
                     xtr_lower: float = 1.0) -> dict:
    """Cl, Cd, Cm (¼ хорды), переход сверху/снизу, достоверность — векторно по alpha и re."""
    al = np.atleast_1d(np.asarray(alpha_deg, float))
    re = np.atleast_1d(np.asarray(re, float))
    n = max(len(al), len(re))
    al, re = np.broadcast_to(al, (n,)), np.broadcast_to(re, (n,))
    ar = np.radians(al)
    cols = [*[np.full(n, kp["upper_weights"][i]) for i in range(8)],
            *[np.full(n, kp["lower_weights"][i]) for i in range(8)],
            np.full(n, kp["leading_edge_weight"]), np.full(n, kp["TE_thickness"] * 50),
            np.sin(2 * ar), np.cos(ar), 1 - np.cos(ar) ** 2, (np.log(re) - 12.5) / 3.5,
            np.full(n, (n_crit - 9) / 4.5), np.full(n, xtr_upper), np.full(n, xtr_lower)]
    x = np.stack(cols, axis=1)
    y = _forward(x)
    xf = x.copy()
    xf[:, :8] = -x[:, 8:16]
    xf[:, 8:16] = -x[:, :8]
    xf[:, 16] = -x[:, 16]
    xf[:, 18] = -x[:, 18]
    xf[:, 23], xf[:, 24] = x[:, 24], x[:, 23]
    yf = _forward(xf)
    yu = yf.copy()
    yu[:, 1] = -yf[:, 1]
    yu[:, 3] = -yf[:, 3]
    yu[:, 4], yu[:, 5] = yf[:, 5], yf[:, 4]
    m = (y + yu) / 2
    conf = 1 / (1 + np.exp(-np.clip(m[:, 0], -500, 500)))
    return {"alpha_deg": al.copy(), "re": re.copy(), "cl": m[:, 1] / 2, "cd": np.exp((m[:, 2] - 2) * 2),
            "cm": m[:, 3] / 20, "xtr_upper": np.clip(m[:, 4], 0, 1), "xtr_lower": np.clip(m[:, 5], 0, 1),
            "confidence": conf}


@lru_cache(maxsize=512)
def _kp_for(spec: str) -> tuple:
    from .airfoils import get_airfoil
    kp = kulfan_parameters(get_airfoil(spec).points())
    return (tuple(kp["upper_weights"]), tuple(kp["lower_weights"]), kp["leading_edge_weight"], kp["TE_thickness"])


def airfoil_aero(spec: str, alpha_deg, re, n_crit: float = 9.0) -> dict:
    """Вязкие характеристики профиля по строке wing.airfoil (NACA, имя из базы, файл .dat)."""
    u, lo, le, te = _kp_for(spec)
    return aero_from_kulfan({"upper_weights": np.array(u), "lower_weights": np.array(lo),
                             "leading_edge_weight": le, "TE_thickness": te}, alpha_deg, re, n_crit)


def kp_of(spec: str) -> dict:
    u, lo, le, te = _kp_for(spec)
    return {"upper_weights": np.array(u), "lower_weights": np.array(lo), "leading_edge_weight": le, "TE_thickness": te}


def viscous_polar(spec: str, re: float, alphas=None, n_crit: float = 9.0) -> dict:
    """Поляра при числе Рейнольдса re: списки и характерные точки (Clmax, αкрит, (Cl/Cd)max, Cd min…)."""
    return polar_from_kp(kp_of(spec), re, alphas, n_crit)


def polar_from_kp(kp: dict, re: float, alphas=None, n_crit: float = 9.0) -> dict:
    al = np.arange(-10.0, 20.01, 0.5) if alphas is None else np.asarray(alphas, float)
    r = aero_from_kulfan(kp, al, re, n_crit)
    cl, cd, cm, conf = r["cl"], r["cd"], r["cm"], r["confidence"]
    ld = cl / cd
    ok = conf >= 0.5
    sel = np.where(ok)[0] if ok.any() else np.arange(len(al))
    pos = sel[al[sel] >= -2]
    i_cl = int(pos[np.argmax(cl[pos])]) if len(pos) else int(np.argmax(cl))
    i_ld = int(sel[np.argmax(ld[sel])])
    i_cd = int(sel[np.argmin(cd[sel])])
    lin = sel[(al[sel] >= -2) & (al[sel] <= 6)]
    if len(lin) >= 3:
        slope, icpt = np.polyfit(np.radians(al[lin]), cl[lin], 1)
        a0 = -math.degrees(icpt / slope)
    else:
        slope, a0 = float("nan"), float("nan")
    return {"re": float(re), "n_crit": n_crit, "alpha_deg": al.tolist(), "cl": cl.tolist(), "cd": cd.tolist(),
            "cm": cm.tolist(), "cl_cd": ld.tolist(), "xtr_upper": r["xtr_upper"].tolist(),
            "xtr_lower": r["xtr_lower"].tolist(), "confidence": conf.tolist(),
            "cl_max": float(cl[i_cl]), "alpha_stall_deg": float(al[i_cl]),
            "ld_max": float(ld[i_ld]), "alpha_ld_max_deg": float(al[i_ld]), "cl_at_ld_max": float(cl[i_ld]),
            "cd_min": float(cd[i_cd]), "cl_at_cd_min": float(cl[i_cd]),
            "cl_alpha_per_rad": float(slope), "alpha0_deg": float(a0),
            "cm0": float(np.interp(0.0, al, cm)), "min_confidence": float(conf.min())}


RE_SET = (50e3, 100e3, 200e3, 500e3, 1e6)          # как на airfoiltools.com
