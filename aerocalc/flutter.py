"""Флаттер крыла: метод V-g (k-метод) в модальных координатах.

Структура — формы и частоты балочной МКЭ-модели (изгиб + кручение с инерционной
связью). Аэродинамика — нестационарная теория полос Теодорсена с функцией C(k)
(аппроксимация Р. Т. Джонса), стреловидность учитывается по нормальной к упругой
оси компоненте скорости. Сжимаемость не учитывается (консервативно на дозвуке;
на трансзвуке требуется DLM/CFD-расчёт, напр. ANSYS/NASTRAN SOL145).
"""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import RHO0, isa
from .structures import wing_structural_model
from .units import KT


def theodorsen(k):
    """C(k) ≈ 1 − 0.165/(1 − 0.0455i/k) − 0.335/(1 − 0.3i/k) (Jones)."""
    k = max(k, 1e-6)
    return 1 - 0.165 / (1 - 0.0455j / k) - 0.335 / (1 - 0.3j / k)


def _aero_matrix(wm, ea, rho, k, b_ref, n_dof):
    """Комплексная матрица аэродинамических сил на единицу ω² в физических степенях свободы."""
    A = np.zeros((n_dof, n_dof), complex)
    cosL = wm["cosL"]
    a = 2 * ea - 1
    r = b_ref / k
    for i, (c, wy) in enumerate(zip(wm["chord"], wm["wts"])):
        b = 0.5 * c * cosL
        if wy <= 0 or b <= 0:
            continue
        C = theodorsen(k * b / b_ref)
        p = math.pi * rho
        # h (вниз) = −w ; α = φ
        # L̃ = πρb²(−h + i r α + b a α) + 2πρ b C (i r h + r² α + i r b(½−a) α)
        Lh = p * b * b * (-1) + 2 * p * b * C * (1j * r)
        La = p * b * b * (1j * r + b * a) + 2 * p * b * C * (r * r + 1j * r * b * (0.5 - a))
        Mh = p * b * b * (-b * a) + 2 * p * b * b * (a + 0.5) * C * (1j * r)
        Ma = p * b * b * (-1j * r * b * (0.5 - a) + b * b * (1 / 8 + a * a)) \
            + 2 * p * b * b * (a + 0.5) * C * (r * r + 1j * r * b * (0.5 - a))
        iw, ip = 3 * i, 3 * i + 2
        A[iw, iw] += -Lh * wy          # h = −w
        A[iw, ip] += La * wy
        A[ip, iw] += -Mh * wy
        A[ip, ip] += Ma * wy
    return A


def flutter_analysis(ac, aero, vd_kt: float, n_modes: int = 6) -> dict:
    st = ac.structure
    wm = wing_structural_model(ac, aero, fuel=True)
    K, M = wm["K"], wm["M"]
    Kr, Mr = K[3:, 3:], M[3:, 3:]
    L = np.linalg.cholesky(Mr)
    Li = np.linalg.inv(L)
    w2, V = np.linalg.eigh(Li @ Kr @ Li.T)
    Phi = Li.T @ V[:, :n_modes]                    # Φᵀ M Φ = I
    Om2 = w2[:n_modes]
    Phi_full = np.vstack([np.zeros((3, n_modes)), Phi])
    b_ref = 0.5 * aero.pf.mac * wm["cosL"]
    ea = st.elastic_axis
    results = {}
    for label, h in (("H = 0 (EAS)", 0.0), (f"H = {ac.operations.cruise_altitude_m:.0f} м",
                                            ac.operations.cruise_altitude_m)):
        rho = isa(h).rho
        ks = np.geomspace(3.0, 0.01, 160)
        branches = [[] for _ in range(n_modes)]
        prev = None
        for k in ks:
            A = _aero_matrix(wm, ea, rho, k, b_ref, K.shape[0])
            Q = Phi_full.T @ A @ Phi_full
            Z = np.diag(1 / Om2) @ (np.eye(n_modes) + Q)
            mu = np.linalg.eigvals(Z)
            mu = mu[mu.real > 0]
            om = 1 / np.sqrt(mu.real)
            g = mu.imag / mu.real
            Vt = om * b_ref / k / wm["cosL"]
            pts = list(zip(om, g, Vt))
            if prev is None:
                pts.sort(key=lambda x: x[0])
                order = pts[:n_modes]
            else:
                order, used = [], set()
                for po in prev:
                    j = min((j for j in range(len(pts)) if j not in used),
                            key=lambda j: abs(pts[j][0] - po[0]) / po[0], default=None)
                    if j is None:
                        order.append(po)
                        continue
                    used.add(j)
                    order.append(pts[j])
            prev = order
            for m_i, (o, gg, vv) in enumerate(order):
                branches[m_i].append((vv, gg, o / (2 * math.pi)))
        sig = math.sqrt(rho / RHO0)
        curves, crossings = [], []
        for m_i, br in enumerate(branches):
            br.sort(key=lambda x: x[0])
            Vs = np.array([x[0] for x in br])
            gs = np.array([x[1] for x in br])
            fs = np.array([x[2] for x in br])
            curves.append({"mode": m_i + 1, "V_eas_kt": (Vs * sig / KT).tolist(), "g": gs.tolist(),
                           "f_hz": fs.tolist()})
            for target, tag in ((0.0, "g=0"), (st.structural_damping, "g=g_s")):
                idx = np.where((gs[:-1] < target) & (gs[1:] >= target))[0]
                if len(idx):
                    j = idx[0]
                    t = (target - gs[j]) / (gs[j + 1] - gs[j])
                    v = Vs[j] + t * (Vs[j + 1] - Vs[j])
                    f = fs[j] + t * (fs[j + 1] - fs[j])
                    crossings.append({"mode": m_i + 1, "criterion": tag, "V_tas_kt": v / KT,
                                      "V_eas_kt": v * sig / KT, "f_hz": f})
        crit = [c for c in crossings if c["criterion"] == "g=g_s"]
        vf = min(crit, key=lambda c: c["V_eas_kt"]) if crit else None
        results[label] = {"h_m": h, "curves": curves, "crossings": crossings, "flutter": vf}
    vf_all = [r["flutter"]["V_eas_kt"] for r in results.values() if r["flutter"]]
    vf_min = min(vf_all) if vf_all else None
    req = 1.15 * vd_kt
    return {"method": "V-g (k-метод), полосы Теодорсена, формы МКЭ", "n_modes": n_modes,
            "modal_freqs_hz": (np.sqrt(Om2) / (2 * math.pi)).tolist(),
            "structural_damping": st.structural_damping, "cases": results,
            "flutter_speed_eas_kt": vf_min, "required_eas_kt": req,
            "ok": vf_min is None or vf_min >= req,
            "verdict": ("флаттер не обнаружен в исследованном диапазоне" if vf_min is None else
                        f"V_флаттера = {vf_min:.0f} kt EAS, требуется ≥ {req:.0f} kt (1.15·VD) — "
                        + ("выполнено" if vf_min >= req else "НЕ выполнено"))}
