"""Прочностной анализ крыла методом конечных элементов.

Модель: консольная балка вдоль упругой оси (балочные КЭ Эйлера–Бернулли на изгиб
+ КЭ кручения, 3 степени свободы в узле: w, θ, φ). Сечение — однозамкнутый
кессон (лонжероны + обшивка со «размазанными» стрингерами).
Нагрузки: распределение подъёмной силы по VLM × расчётная перегрузка,
разгрузка массой конструкции, топлива и сосредоточенными массами.
Результаты: прогибы, углы закрутки, Q/M/Mкр, напряжения, эквивалентные
напряжения Мизеса, запасы прочности (разрушающие/текучесть/местная потеря
устойчивости обшивки), собственные частоты и формы, скорость дивергенции.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .atmosphere import RHO0
from .model import Aircraft
from .panel2d import solve_airfoil
from .units import G0, KT

# -------------------------------------------------------------- общий решатель КЭ балки


@dataclass
class BeamModel:
    s: np.ndarray       # координаты узлов вдоль оси, м
    EI: np.ndarray      # по элементам
    GJ: np.ndarray
    m: np.ndarray       # погонная масса по элементам, кг/м
    Ith: np.ndarray     # погонный момент инерции относительно оси, кг·м


def beam_matrices(b: BeamModel):
    n = len(b.s)
    ndof = 3 * n
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    for e in range(n - 1):
        L = b.s[e + 1] - b.s[e]
        bi = [3 * e, 3 * e + 1, 3 * e + 3, 3 * e + 4]
        ti = [3 * e + 2, 3 * e + 5]
        kb = b.EI[e] / L**3 * np.array([[12, 6 * L, -12, 6 * L],
                                        [6 * L, 4 * L**2, -6 * L, 2 * L**2],
                                        [-12, -6 * L, 12, -6 * L],
                                        [6 * L, 2 * L**2, -6 * L, 4 * L**2]])
        mb = b.m[e] * L / 420 * np.array([[156, 22 * L, 54, -13 * L],
                                          [22 * L, 4 * L**2, 13 * L, -3 * L**2],
                                          [54, 13 * L, 156, -22 * L],
                                          [-13 * L, -3 * L**2, -22 * L, 4 * L**2]])
        kt = b.GJ[e] / L * np.array([[1, -1], [-1, 1]])
        mt = b.Ith[e] * L / 6 * np.array([[2, 1], [1, 2]])
        K[np.ix_(bi, bi)] += kb
        M[np.ix_(bi, bi)] += mb
        K[np.ix_(ti, ti)] += kt
        M[np.ix_(ti, ti)] += mt
    return K, M


def solve_static(K, F):
    """Консольное защемление в узле 0."""
    u = np.zeros_like(F)
    u[3:] = np.linalg.solve(K[3:, 3:], F[3:])
    return u


def solve_modes(K, M, n_modes=6):
    Kr, Mr = K[3:, 3:], M[3:, 3:]
    L = np.linalg.cholesky(Mr)
    Li = np.linalg.inv(L)
    A = Li @ Kr @ Li.T
    w2, V = np.linalg.eigh(0.5 * (A + A.T))
    phi = Li.T @ V
    w2 = np.clip(w2, 0, None)
    modes = []
    for k in range(min(n_modes, len(w2))):
        full = np.concatenate([np.zeros(3), phi[:, k]])
        # доля энергии деформации кручения
        u_b = full.copy()
        u_b[2::3] = 0
        u_t = full - u_b
        Eb, Et = u_b @ K @ u_b, u_t @ K @ u_t
        kind = "кручение" if Et > Eb else "изгиб"
        comp = full[0::3] if kind == "изгиб" else full[2::3]
        scale = comp[int(np.argmax(np.abs(comp)))]          # нормировка: max = +1
        modes.append({"freq_hz": math.sqrt(w2[k]) / (2 * math.pi), "type": kind,
                      "w": (full[0::3] / (scale or 1)).tolist(),
                      "phi": (full[2::3] / (scale or 1)).tolist(),
                      "torsion_energy_fraction": float(Et / (Eb + Et + 1e-30))})
    return modes


# -------------------------------------------------------------- сечение кессона

def box_section(ac: Aircraft, chord, eta):
    st = ac.structure
    mat = st.material
    tc = ac.wing.thickness_ratio
    w = (st.rear_spar - st.front_spar) * chord
    h = st.box_height_factor * tc * chord
    ts = st.skin_t_root + (st.skin_t_tip - st.skin_t_root) * eta
    tw = st.web_t_root + (st.web_t_tip - st.web_t_root) * eta
    tse = ts * st.stringer_factor
    cap = st.spar_cap_area_root + (st.spar_cap_area_tip - st.spar_cap_area_root) * eta
    I = 2 * w * tse * (h / 2) ** 2 + 2 * tw * h**3 / 12 + 4 * cap * (h / 2) ** 2
    A_box = w * h
    J = 4 * A_box**2 / (2 * w / ts + 2 * h / tw)
    area = 2 * w * tse + 2 * h * tw + 4 * cap
    return {"w": w, "h": h, "ts": ts, "tw": tw, "I": I, "J": J, "A_box": A_box,
            "area": area, "EI": mat.E * I, "GJ": mat.G * J}


# -------------------------------------------------------------- расчёт крыла

def wing_structural_model(ac: Aircraft, aero, fuel: bool = True) -> dict:
    """Сборка балочной МКЭ-модели полуконсоли: сечения, массы, матрицы K и M
    (с инерционной связью изгиб–кручение от смещения ЦМ сечения и сосредоточенными массами)."""
    st = ac.structure
    pf = aero.pf
    ne = int(st.n_elements)
    sweep_ea = pf.sweep(st.elastic_axis)
    cosL = math.cos(sweep_ea)
    Ls = pf.semi / cosL
    s = np.linspace(0, Ls, ne + 1)
    y = s * cosL
    eta = y / pf.semi
    chord = pf.chord(y)
    sec = [box_section(ac, c, e) for c, e in zip(chord, eta)]
    EIn = np.array([q["EI"] for q in sec])
    GJn = np.array([q["GJ"] for q in sec])
    mid = lambda a: 0.5 * (a[:-1] + a[1:])
    # распределение массы крыла ∝ хорде; топливо ∝ хорде² (объём кессона)
    m_w = chord / np.trapezoid(chord, y) * st.wing_mass / 2           # кг/м по размаху
    c2 = np.where(eta <= st.fuel_span_fraction, chord**2, 0.0)
    m_f_full = c2 / max(np.trapezoid(c2, y), 1e-9) * (ac.mass.max_fuel / 2)
    m_tot = m_w + (m_f_full if fuel else 0.0)
    wts = np.zeros_like(y)
    dy = np.diff(y)
    wts[:-1] += dy / 2
    wts[1:] += dy / 2
    beam = BeamModel(s, mid(EIn), mid(GJn), mid(m_tot) / cosL, mid(m_tot * (0.25 * chord) ** 2) / cosL)
    K, M = beam_matrices(beam)
    d = st.cg_offset * chord
    mi = m_tot * wts
    for i in range(len(s)):
        M[3 * i, 3 * i + 2] += -mi[i] * d[i]
        M[3 * i + 2, 3 * i] += -mi[i] * d[i]
        M[3 * i + 2, 3 * i + 2] += mi[i] * d[i] ** 2
    for pm in st.point_masses:
        k = int(np.argmin(np.abs(y - pm["y"])))
        M[3 * k, 3 * k] += pm["mass"]
    return {"s": s, "y": y, "eta": eta, "chord": chord, "sec": sec, "EIn": EIn, "GJn": GJn,
            "m_w": m_w, "m_f_full": m_f_full, "wts": wts, "cosL": cosL, "Ls": Ls,
            "sweep_ea": sweep_ea, "K": K, "M": M}


def divergence_pressure(ac: Aircraft, wm: dict, a0: float = 2 * math.pi) -> float:
    """Скоростной напор дивергенции, Па: K·x = q·Ka·x, эффективный угол α = φ·cosΛ − w'·sinΛ
    (Hodges & Pierce). Для стреловидности назад изгиб разгружает крыло и q_D растёт."""
    st = ac.structure
    cosL, sinL = wm["cosL"], math.sin(wm["sweep_ea"])
    n = len(wm["s"])
    Ka = np.zeros((3 * n, 3 * n))
    for i in range(n):
        c_n = wm["chord"][i] * cosL
        e = (st.elastic_axis - 0.25) * c_n
        ds = wm["wts"][i] / cosL
        f = c_n * a0 * ds
        Ka[3 * i, 3 * i + 2] += f * cosL
        Ka[3 * i, 3 * i + 1] += -f * sinL
        Ka[3 * i + 2, 3 * i + 2] += e * f * cosL
        Ka[3 * i + 2, 3 * i + 1] += -e * f * sinL
    lam = np.linalg.eigvals(np.linalg.solve(wm["K"][3:, 3:], Ka[3:, 3:]))
    pos = [l.real for l in lam if l.real > 1e-12 and abs(l.imag) < 1e-6 * max(abs(l.real), 1e-30)]
    return 1 / max(pos) if pos else float("inf")


def wing_fem(ac: Aircraft, aero, vn: dict) -> dict:
    st = ac.structure
    mat = st.material
    pf = aero.pf
    ne = int(st.n_elements)
    wm = wing_structural_model(ac, aero)
    s, y, chord, sec = wm["s"], wm["y"], wm["chord"], wm["sec"]
    EIn, GJn, m_w, m_f_full, wts = wm["EIn"], wm["GJn"], wm["m_w"], wm["m_f_full"], wm["wts"]
    sweep_ea, Ls, K, M = wm["sweep_ea"], wm["Ls"], wm["K"], wm["M"]

    # форма распределения подъёмной силы (VLM) при CL на VC
    vc = vn["speeds_kt"]["VC"] * KT
    q_vc = 0.5 * RHO0 * vc**2
    n_d = vn["n_design_limit"]
    vlm = aero.vlm
    cl_req = n_d * ac.mass.mtow * G0 / (q_vc * ac.wing.area)
    alpha = math.degrees(aero.alpha0["clean"] + cl_req / aero.vlm_cla)
    res = vlm.solve(alpha)
    half = vlm.y_strip >= 0
    ys, ccl = vlm.y_strip[half], (res.cl * res.chord)[half]
    ccl_y = np.interp(y, ys, ccl)
    shape = ccl_y / np.trapezoid(ccl_y, y)                         # ∫shape dy = 1 на консоль
    cm0 = solve_airfoil(ac.wing.airfoil, 0.0, 120).cm_c4
    e_arm = (st.elastic_axis - 0.25) * chord                       # АЦ впереди ЖО → кабрирующий

    mzfw = min(ac.mass.mtow, ac.mass.oew + ac.mass.max_payload)
    cases = {
        "MTOW, полные баки": (ac.mass.mtow, m_f_full),
        "MZFW, без топлива в крыле": (mzfw, np.zeros_like(y)),
    }

    out_cases = []
    for name, (W, m_f) in cases.items():
        lift = n_d * W * G0 / 2 * shape                            # Н/м по размаху
        inert = n_d * G0 * (m_w + m_f)
        fz = lift - inert
        tq = lift * e_arm + q_vc * chord**2 * cm0                  # Н·м/м
        Fz = fz * wts
        Tq = tq * wts
        for pm in st.point_masses:
            k = int(np.argmin(np.abs(y - pm["y"])))
            Fz[k] -= n_d * G0 * pm["mass"]
        F = np.zeros(3 * len(s))
        F[0::3] = Fz
        F[2::3] = Tq
        u = solve_static(K, F)
        # внутренние усилия из равновесия консоли
        V = np.array([Fz[i:].sum() for i in range(len(s))])
        Mb = np.array([(Fz[i:] * (s[i:] - s[i])).sum() for i in range(len(s))])
        T = np.array([Tq[i:].sum() for i in range(len(s))])
        sig = np.array([abs(Mb[i]) * sec[i]["h"] / 2 / sec[i]["I"] for i in range(len(s))])
        tau_s = np.array([abs(T[i]) / (2 * sec[i]["A_box"] * sec[i]["ts"]) for i in range(len(s))])
        tau_w = np.array([abs(V[i]) / (2 * sec[i]["h"] * sec[i]["tw"])
                          + abs(T[i]) / (2 * sec[i]["A_box"] * sec[i]["tw"]) for i in range(len(s))])
        vm_skin = np.sqrt(sig**2 + 3 * tau_s**2)
        vm_web = math.sqrt(3) * tau_w
        vm = np.maximum(vm_skin, vm_web)
        sig_cr = np.minimum(3.62 * mat.E * (np.array([q["ts"] for q in sec]) / st.stringer_pitch) ** 2,
                            mat.sigma_yield)
        with np.errstate(divide="ignore"):
            ms_ult = mat.sigma_ult / (st.safety_factor * vm) - 1
            ms_yld = mat.sigma_yield / vm - 1
            ms_buck = sig_cr / sig - 1
        out_cases.append({
            "name": name, "mass_kg": W, "n": n_d,
            "y_m": y.tolist(), "deflection_m": u[0::3].tolist(),
            "nodal_Fz_N": Fz.tolist(), "nodal_T_Nm": Tq.tolist(),
            "twist_deg": np.degrees(u[2::3]).tolist(),
            "shear_N": V.tolist(), "bending_Nm": Mb.tolist(), "torque_Nm": T.tolist(),
            "sigma_bending_MPa": (sig / 1e6).tolist(), "von_mises_MPa": (vm / 1e6).tolist(),
            "ms_ultimate": np.where(np.isfinite(ms_ult), ms_ult, 99).tolist(),
            "ms_yield": np.where(np.isfinite(ms_yld), ms_yld, 99).tolist(),
            "ms_buckling": np.where(np.isfinite(ms_buck), ms_buck, 99).tolist(),
            "tip_deflection_m": float(u[-3]), "tip_twist_deg": float(math.degrees(u[-1])),
            "root_bending_Nm": float(Mb[0]), "root_shear_N": float(V[0]),
            "root_torque_Nm": float(T[0]),
            "max_von_mises_MPa": float(vm.max() / 1e6),
            "min_ms_ultimate": float(np.nanmin(ms_ult[:-1])),
            "min_ms_yield": float(np.nanmin(ms_yld[:-1])),
            "min_ms_buckling": float(np.nanmin(ms_buck[:-1])),
            "critical_station_m": float(y[int(np.nanargmin(ms_ult[:-1]))]),
        })

    modes = solve_modes(K, M, 6)
    f_b = next((m["freq_hz"] for m in modes if m["type"] == "изгиб"), float("nan"))
    f_t = next((m["freq_hz"] for m in modes if m["type"] == "кручение"), float("nan"))

    # дивергенция: МКЭ статической аэроупругости (теория полос, связь изгиб–кручение от стреловидности)
    qD = divergence_pressure(ac, wm)
    vdiv = math.sqrt(2 * qD / RHO0) if math.isfinite(qD) else float("inf")
    vd = vn["speeds_kt"]["VD"] * KT
    req = 1.2 if ac.operations.certification == "CS-23" else 1.15

    box_mass = 2 * mat.rho * np.trapezoid([q["area"] for q in sec], s)
    crit = min(out_cases, key=lambda c: c["min_ms_ultimate"])
    status = "ПРОЧНОСТЬ ОБЕСПЕЧЕНА" if crit["min_ms_ultimate"] >= 0 and \
        min(c["min_ms_buckling"] for c in out_cases) >= 0 else "ТРЕБУЕТСЯ ДОРАБОТКА"
    return {
        "material": mat.name, "n_elements": ne, "n_dof": 3 * (ne + 1),
        "beam_length_m": Ls, "elastic_axis_sweep_deg": math.degrees(sweep_ea),
        "nodal_mass_kg": ((m_w + m_f_full) * wts).tolist(),
        "section": {"y_m": y.tolist(), "x_ea_m": (pf.x_le(y) + st.elastic_axis * chord).tolist(), "EI_Nm2": EIn.tolist(), "GJ_Nm2": GJn.tolist(),
                    "box_height_m": [q["h"] for q in sec], "skin_t_mm": [q["ts"] * 1e3 for q in sec]},
        "cases": out_cases, "critical_case": crit["name"], "status": status,
        "modes": modes, "f_bending1_hz": f_b, "f_torsion1_hz": f_t,
        "freq_ratio_torsion_bending": f_t / f_b if f_b else float("nan"),
        "divergence_speed_eas_kt": vdiv / KT, "divergence_required_kt": req * vd / KT,
        "divergence_ok": vdiv >= req * vd,
        "box_structural_mass_kg": float(box_mass), "wing_mass_input_kg": st.wing_mass,
        "airfoil_cm0": cm0,
    }
