"""Пиротехнический (ракетный) старт.

Два варианта (Launch.type):

* ``rail`` — старт с направляющей пусковой установки (длина 0 — безразбежный старт, ZLL).
  Участок движения по направляющей (трение, нормальная реакция) и свободный полёт:
  продольное движение с 3 степенями свободы (x, z, θ) в земных осях — нулевая начальная
  скорость не вызывает особенности. Учитываются: профиль тяги ускорителей, наклон и смещение
  линии тяги относительно центра масс (момент тангажа), тяга маршевого двигателя, CL(α) взлётной
  конфигурации с закритической областью, демпфирование и эффективность руля высоты
  (производные из модуля динамики), выгорание топлива и сброс корпусов ускорителей,
  удержание угла тангажа автопилотом.
* ``ground`` — разбег с ускорителями (RATO/JATO): сравнение с обычным взлётом.

Результат: скорость схода, перегрузки, просадка траектории, минимальная скорость относительно
k·VS, максимальный угол атаки, отклонение по тангажу, потребная тяга ускорителей, импульс и масса
топлива, чувствительность к смещению линии тяги.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .atmosphere import isa
from .dynamics import FlightDynamics, inertia
from .stability import static_stability
from .units import G0, KT

KTH, KQ = 1.6, 0.35          # коэффициенты автопилота: δe = Kθ·Δθ + Kq·q  (рад, рад/с)


def booster_thrust(lc, t: float) -> float:
    """Суммарная тяга ускорителей в момент t, Н (средняя за время работы = booster_thrust_N)."""
    tb = lc.booster_burn_s
    if t < 0 or t > tb or tb <= 0:
        return 0.0
    x = t / tb
    k = {"progressive": 0.6 + 0.8 * x, "regressive": 1.4 - 0.8 * x}.get(lc.thrust_profile, 1.0)
    return lc.booster_count * lc.booster_thrust_N * k


def propellant_mass(lc) -> float:
    """Масса топлива всех ускорителей, кг (задана или по удельному импульсу)."""
    if lc.propellant_mass_kg > 0:
        return lc.booster_count * lc.propellant_mass_kg
    return lc.booster_count * lc.booster_thrust_N * lc.booster_burn_s / (lc.isp_s * G0)


class LaunchSim:
    def __init__(self, ac, aero, perf, stab=None):
        self.ac, self.aero, self.perf = ac, aero, perf
        lc = ac.launch
        self.lc = lc
        self.h0 = ac.operations.field_elevation_m
        self.rho = isa(self.h0).rho
        self.m_ac = lc.launch_mass_kg if lc.launch_mass_kg > 0 else ac.mass.mtow
        self.S, self.c = ac.wing.area, aero.pf.mac
        self.iw = math.radians(ac.wing.incidence_deg)
        self.vs = perf.v_stall(self.m_ac, self.h0, "takeoff")
        self.v_safe = lc.min_speed_factor * self.vs
        al, cl = aero.lift_curve("takeoff", np.linspace(-25, 60, 341), 0.1)
        self._al, self._cl = np.radians(al), cl
        self.a_stall = aero.alpha_stall("takeoff", 0.1)
        self.cd0 = aero.cd0(0.1, self.h0, "takeoff")
        self.K = aero.k_factor("takeoff", mach=0.1)
        stab = stab or static_stability(ac, aero)
        M_safe = max(self.v_safe / isa(self.h0).a, 0.05)
        d = FlightDynamics(ac, aero, stab).derivatives(self.h0, M_safe, self.m_ac, "takeoff")
        self.CMa, self.CMq, self.CMde = d["CMa"], d["CMq"], d["CMde"]
        self.CLde = d["CLde"]
        # балансировка при δe = 0 на безопасной скорости
        cl_trim = self.m_ac * G0 / (0.5 * self.rho * self.v_safe**2 * self.S)
        self.a_trim = aero.alpha0["takeoff"] + cl_trim / aero.cl_alpha(M_safe)
        self.Cm0 = -self.CMa * self.a_trim
        self.Iyy = inertia(ac, self.m_ac)[1]
        self.de_max = math.radians(min(lc.elevator_max_deg, ac.controls.max_elevator_deg))

    # ---------------------------------------------------------------- модель сил
    def CL(self, a):
        return float(np.interp(a, self._al, self._cl, left=-0.8 * self._cl.max(), right=0.0))

    def CD(self, a, cl):
        cd = self.cd0 + self.K * cl**2
        if abs(a) > self.a_stall:
            cd += 1.2 * math.sin(abs(a) - self.a_stall) ** 2 + 0.3 * math.sin(abs(a)) ** 2
        return cd

    def masses(self, t):
        """(масса, доля выгоревшего топлива)"""
        lc = self.lc
        mp = propellant_mass(lc)
        tb = lc.booster_burn_s
        if tb <= 0:
            frac = 1.0
        else:
            x = min(max(t / tb, 0.0), 1.0)
            frac = {"progressive": 0.6 * x + 0.4 * x * x, "regressive": 1.4 * x - 0.4 * x * x}.get(
                lc.thrust_profile, x)
        case = lc.booster_count * lc.booster_case_mass_kg if t < tb + lc.jettison_delay_s else 0.0
        return self.m_ac + case + mp * (1 - frac), frac

    def forces(self, t, st, on_rail, de):
        """Силы и момент в земных осях. st = [x, z, vx, vz, θ, q]."""
        lc = self.lc
        _, _, vx, vz, th, q = st
        V = math.hypot(vx, vz)
        gam = math.atan2(vz, vx) if V > 0.3 else th
        a = th - gam + self.iw
        qd = 0.5 * self.rho * V**2
        cl = self.CL(a) + self.CLde * de
        cd = self.CD(a, cl)
        L, D = qd * self.S * cl, qd * self.S * cd
        Tb = booster_thrust(lc, t)
        Te = self.perf.thrust(max(V, 0.0), self.h0) if lc.engine_on else 0.0
        bt = th + math.radians(lc.booster_angle_deg)
        Fx = -D * math.cos(gam) - L * math.sin(gam) + Tb * math.cos(bt) + Te * math.cos(th)
        Fz = -D * math.sin(gam) + L * math.cos(gam) + Tb * math.sin(bt) + Te * math.sin(th)
        Vm = max(V, 1.0)
        Cm = self.Cm0 + self.CMa * a + self.CMq * q * self.c / (2 * Vm) + self.CMde * de
        My = qd * self.S * self.c * Cm + Tb * lc.thrust_line_offset_m + Te * lc.engine_offset_m
        return Fx, Fz, My, {"V": V, "gamma": gam, "alpha": a, "CL": cl, "Tb": Tb, "Te": Te, "L": L, "D": D}

    def elevator(self, th, q, th_cmd):
        if not self.lc.autopilot:
            return 0.0
        return float(np.clip(KTH * (th - th_cmd) + KQ * q, -self.de_max, self.de_max))

    # ---------------------------------------------------------------- интегрирование
    def run(self, dt: float = 0.004, T: float | None = None) -> dict:
        lc = self.lc
        T = lc.sim_time_s if T is None else T
        gr = math.radians(lc.rail_angle_deg)
        th0 = gr + math.radians(lc.mount_incidence_deg)
        th_cmd = math.radians(lc.pitch_hold_deg) if lc.pitch_hold_deg != 0 else th0
        L_r = max(lc.rail_length_m, 0.0)
        z0 = lc.rail_height_m - L_r * math.sin(gr)
        st = np.array([0.0, z0, 0.0, 0.0, th0, 0.0])
        s_r, v_r = 0.0, 0.0
        on_rail = L_r > 0
        t = 0.0
        hist = []
        exit_ = None
        mu = lc.rail_friction
        er = np.array([math.cos(gr), math.sin(gr)])
        nr = np.array([-math.sin(gr), math.cos(gr)])
        crashed = False

        def rail_acc(t, v):
            m, _ = self.masses(t)
            s_ = np.array([0, 0, v * er[0], v * er[1], th0, 0.0])
            Fx, Fz, _, info = self.forces(t, s_, True, 0.0)
            F = np.array([Fx, Fz - m * G0])
            Fn = float(F @ nr)
            Ft = float(F @ er)
            fr = mu * abs(Fn)
            a = (Ft - fr) / m
            if v <= 1e-6 and a < 0:
                a = 0.0
            return a, Fn, fr, info, m

        def free_deriv(t, s):
            m, _ = self.masses(t)
            de = self.elevator(s[4], s[5], th_cmd)
            Fx, Fz, My, _ = self.forces(t, s, False, de)
            return np.array([s[2], s[3], Fx / m, Fz / m - G0, s[5], My / self.Iyy])

        n_steps = int(T / dt)
        for _ in range(n_steps + 1):
            m, frac = self.masses(t)
            if on_rail:
                a, Fn, fr, info, _ = rail_acc(t, v_r)
                th, q, de = th0, 0.0, 0.0
                # удельная сила (показания акселерометра): вдоль направляющей и по нормали к ней
                nx = a / G0 + math.sin(gr)
                nz = math.cos(gr)          # реакция направляющей уравновешивает нормальные силы
                pos = np.array([s_r * er[0], z0 + s_r * er[1]])
                vel = v_r * er
            else:
                de = self.elevator(st[4], st[5], th_cmd)
                Fx, Fz, My, info = self.forces(t, st, False, de)
                th, q = st[4], st[5]
                bx = np.array([math.cos(th), math.sin(th)])
                bz = np.array([-math.sin(th), math.cos(th)])
                f = np.array([Fx, Fz]) / (m * G0)
                nx, nz = float(f @ bx), float(f @ bz)
                pos, vel = st[:2], st[2:4]
            V = float(np.hypot(*vel))
            hist.append([t, pos[0], pos[1], V, math.degrees(th), math.degrees(info["alpha"]),
                         math.degrees(math.atan2(vel[1], vel[0])) if V > 0.3 else math.degrees(th),
                         nx, nz, math.degrees(de), m, info["Tb"], info["Te"], math.degrees(q), int(on_rail)])
            if t >= T:
                break
            if on_rail:
                a1 = rail_acc(t, v_r)[0]
                a2 = rail_acc(t + dt, v_r + a1 * dt)[0]
                v_new = v_r + 0.5 * (a1 + a2) * dt
                s_r += 0.5 * (v_r + v_new) * dt
                v_r = v_new
                t += dt
                if s_r >= L_r:
                    on_rail = False
                    st = np.array([L_r * er[0], z0 + L_r * er[1], v_r * er[0], v_r * er[1], th0, 0.0])
                    exit_ = {"t_s": t, "V_ms": v_r, "x_m": st[0], "z_m": st[1]}
            else:
                if exit_ is None:
                    exit_ = {"t_s": t, "V_ms": float(np.hypot(st[2], st[3])), "x_m": st[0], "z_m": st[1]}
                k1 = free_deriv(t, st)
                k2 = free_deriv(t + dt / 2, st + dt / 2 * k1)
                k3 = free_deriv(t + dt / 2, st + dt / 2 * k2)
                k4 = free_deriv(t + dt, st + dt * k3)
                st = st + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                t += dt
                if st[1] <= 0.0:
                    crashed = True
                    hist.append([t, st[0], 0.0, float(np.hypot(st[2], st[3])), math.degrees(st[4]),
                                 hist[-1][5], hist[-1][6], hist[-1][7], hist[-1][8], hist[-1][9], m, 0, 0,
                                 math.degrees(st[5]), 0])
                    break
        return self._evaluate(np.array(hist), exit_, crashed, th_cmd)

    # ---------------------------------------------------------------- оценка
    def _evaluate(self, H, exit_, crashed, th_cmd) -> dict:
        lc = self.lc
        cols = ["t", "x", "z", "V", "theta", "alpha", "gamma", "nx", "nz", "de", "mass", "Tb", "Te", "q", "rail"]
        tb = lc.booster_burn_s
        free = H[H[:, 14] == 0]
        exit_ = exit_ or {"t_s": H[-1, 0], "V_ms": H[-1, 3], "x_m": H[-1, 1], "z_m": H[-1, 2]}
        i_b = int(np.searchsorted(H[:, 0], tb)) if tb > 0 else 0
        i_b = min(i_b, len(H) - 1)
        after = H[H[:, 0] >= exit_["t_s"]]
        V_b = float(H[i_b, 3])
        # VS по текущей массе (ускорители сброшены — масса самолёта)
        vs_t = self.vs * np.sqrt(H[:, 10] / self.m_ac)
        ratio = H[:, 3] / vs_t
        post = H[:, 0] >= max(tb, exit_["t_s"])
        v_ratio_min_post = float(ratio[post].min()) if post.any() else float("nan")
        z_exit = exit_["z_m"]
        sink = float(max(z_exit - after[:, 2].min(), 0.0)) if len(after) else 0.0
        n_x_max = float(H[:, 7].max())
        alpha_max = float(free[:, 5].max()) if len(free) else float(H[:, 5].max())
        th_dev = float(np.abs(free[:, 4] - math.degrees(th_cmd)).max()) if len(free) else 0.0
        mp = propellant_mass(lc)
        impulse = lc.booster_count * lc.booster_thrust_N * tb
        v_exit = exit_["V_ms"]
        end = H[-1]
        verdict = []
        ok = True
        if crashed:
            ok = False
            verdict.append(f"Столкновение с землёй через {end[0]:.2f} с — старт не обеспечен")
        if n_x_max > lc.n_max_allow:
            ok = False
            verdict.append(f"Продольная перегрузка {n_x_max:.1f} > допустимой {lc.n_max_allow:.1f}")
        if V_b < self.v_safe:
            ok = False
            verdict.append(f"Скорость к концу работы ускорителей {V_b / KT:.0f} kt < {lc.min_speed_factor:.2f}·VS = "
                           f"{self.v_safe / KT:.0f} kt — увеличьте импульс ускорителя")
        if math.radians(alpha_max) > self.a_stall:
            ok = False
            verdict.append(f"Угол атаки {alpha_max:.1f}° выше угла сваливания {math.degrees(self.a_stall):.1f}°")
        if v_ratio_min_post < 1.0 and not crashed:
            ok = False
            verdict.append(f"После выгорания скорость падает до {v_ratio_min_post:.2f}·VS — сваливание")
        if th_dev > 10:
            verdict.append(f"Отклонение по тангажу {th_dev:.1f}° — проверьте смещение линии тяги "
                           "относительно центра масс и угол установки ускорителя")
        if not crashed and end[6] < 0 and end[3] < 1.3 * vs_t[-1]:
            verdict.append("В конце расчёта самолёт снижается на малой скорости — маршевой тяги недостаточно "
                           "для набора высоты")
        if ok:
            verdict.insert(0, "Старт обеспечен: скорость, перегрузка и угол атаки в допустимых пределах")
        idx = np.linspace(0, len(H) - 1, min(len(H), 500)).astype(int)
        return {
            "launch_mass_kg": float(H[0, 10]), "aircraft_mass_kg": self.m_ac,
            "propellant_mass_kg": mp, "total_impulse_Ns": impulse,
            "VS_takeoff_kt": self.vs / KT, "V_safe_kt": self.v_safe / KT,
            "rail_exit": {"t_s": exit_["t_s"], "V_kt": v_exit / KT, "V_ms": v_exit,
                          "V_over_VS": v_exit / self.vs},
            "burnout": {"t_s": tb, "V_kt": V_b / KT, "V_over_VS": V_b / self.vs, "h_m": float(H[i_b, 2]),
                        "x_m": float(H[i_b, 1])},
            "n_x_max": n_x_max, "n_z_range": [float(H[:, 8].min()), float(H[:, 8].max())],
            "alpha_max_deg": alpha_max, "alpha_stall_deg": math.degrees(self.a_stall),
            "theta_cmd_deg": math.degrees(th_cmd), "theta_deviation_deg": th_dev,
            "sink_below_exit_m": sink, "min_height_m": float(after[:, 2].min()) if len(after) else float(H[0, 2]),
            "min_V_over_VS_after_burnout": v_ratio_min_post,
            "end": {"t_s": float(end[0]), "V_kt": float(end[3]) / KT, "h_m": float(end[2]),
                    "gamma_deg": float(end[6]), "x_m": float(end[1])},
            "crashed": crashed, "ok": ok, "verdict": verdict,
            "history": {c: H[idx, i].tolist() for i, c in enumerate(cols)},
        }


# ---------------------------------------------------------------- исследования

def _with(ac, **kw):
    a2 = copy.deepcopy(ac)
    for k, v in kw.items():
        setattr(a2.launch, k, v)
    return a2


def required_thrust(ac, aero, perf, stab) -> dict:
    """Минимальная средняя тяга ускорителей (при заданном времени работы), при которой
    к моменту выгорания V ≥ k·VS и нет касания земли."""
    lc = ac.launch

    def ok(T):
        r = LaunchSim(_with(ac, booster_thrust_N=T / lc.booster_count), aero, perf, stab).run(dt=0.008)
        return (not r["crashed"]) and r["burnout"]["V_kt"] * KT >= r["V_safe_kt"] * KT * 0.999

    m = (lc.launch_mass_kg or ac.mass.mtow) * G0
    lo, hi = 0.2 * m, 30 * m
    if not ok(hi):
        return {"found": False, "thrust_N": None}
    if ok(lo):
        return {"found": True, "thrust_N": lo}
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    T = hi
    return {"found": True, "thrust_N": T, "thrust_to_weight": T / m,
            "impulse_Ns": T * lc.booster_burn_s,
            "propellant_kg": T * lc.booster_burn_s / (lc.isp_s * G0),
            "current_margin_pct": 100 * (lc.booster_count * lc.booster_thrust_N / T - 1)}


def offset_sensitivity(ac, aero, perf, stab, offsets=None) -> dict:
    """Влияние смещения линии тяги ускорителя от центра масс (с автопилотом и без)."""
    offsets = np.linspace(-0.04, 0.04, 9) if offsets is None else np.asarray(offsets)
    rows = []
    for e in offsets:
        r_ap = LaunchSim(_with(ac, thrust_line_offset_m=float(e), autopilot=True), aero, perf, stab).run(dt=0.008)
        r_no = LaunchSim(_with(ac, thrust_line_offset_m=float(e), autopilot=False), aero, perf, stab).run(dt=0.008)
        rows.append({"offset_m": float(e),
                     "theta_dev_ap_deg": r_ap["theta_deviation_deg"], "alpha_max_ap_deg": r_ap["alpha_max_deg"],
                     "ok_ap": r_ap["ok"],
                     "theta_dev_free_deg": r_no["theta_deviation_deg"], "alpha_max_free_deg": r_no["alpha_max_deg"],
                     "ok_free": r_no["ok"]})
    ok_ap = [r["offset_m"] for r in rows if r["ok_ap"]]
    return {"rows": rows, "allowed_range_ap_m": [min(ok_ap), max(ok_ap)] if ok_ap else None}


def ground_rato(ac, aero, perf) -> dict:
    """Разбег с ускорителями (RATO) против обычного взлёта."""
    lc, op = ac.launch, ac.operations
    m = (lc.launch_mass_kg or ac.mass.mtow)
    h = op.field_elevation_m
    rho = isa(h).rho
    vs = perf.v_stall(m, h, "takeoff")
    v_lof = 1.1 * vs
    K = aero.k_factor("takeoff", op.wing_height_m)
    cd0 = aero.cd0(0.15, h, "takeoff")
    CLg = 0.25 + 0.4 * ac.wing.takeoff.dCLmax
    S = ac.wing.area
    mp = propellant_mass(lc)

    def roll(boost: bool):
        V = s = t = 0.0
        dt = 0.01
        while V < v_lof and t < 300:
            mass = m + (lc.booster_count * lc.booster_case_mass_kg + mp * max(1 - t / max(lc.booster_burn_s, 1e-6), 0)
                        if boost else 0.0)
            q = 0.5 * rho * V**2
            L = q * S * CLg
            D = q * S * (cd0 + K * CLg**2)
            Tb = booster_thrust(lc, t) if boost else 0.0
            ba = math.radians(lc.booster_angle_deg)
            a = (perf.thrust(V, h) + Tb * math.cos(ba) - D
                 - op.runway_mu * max(mass * G0 - L - Tb * math.sin(ba), 0)) / mass
            V += a * dt
            s += V * dt
            t += dt
        return s, t

    s0, t0 = roll(False)
    s1, t1 = roll(True)
    return {"v_lof_kt": v_lof / KT, "ground_roll_normal_m": s0, "time_normal_s": t0,
            "ground_roll_rato_m": s1, "time_rato_s": t1, "reduction_pct": 100 * (1 - s1 / s0),
            "boosters_burn_out_before_liftoff": t1 >= lc.booster_burn_s,
            "total_impulse_Ns": lc.booster_count * lc.booster_thrust_N * lc.booster_burn_s,
            "propellant_mass_kg": mp}


def launch_analysis(ac, aero, perf, stab=None) -> dict:
    lc = ac.launch
    stab = stab or static_stability(ac, aero)
    out = {"type": lc.type, "params": {
        "rail_length_m": lc.rail_length_m, "rail_angle_deg": lc.rail_angle_deg,
        "booster_count": lc.booster_count, "booster_thrust_N": lc.booster_thrust_N,
        "booster_burn_s": lc.booster_burn_s, "thrust_profile": lc.thrust_profile,
        "booster_angle_deg": lc.booster_angle_deg, "thrust_line_offset_m": lc.thrust_line_offset_m,
        "isp_s": lc.isp_s, "engine_on": lc.engine_on, "autopilot": lc.autopilot}}
    if lc.type == "ground":
        out["ground"] = ground_rato(ac, aero, perf)
        return out
    sim = LaunchSim(ac, aero, perf, stab)
    out["nominal"] = sim.run()
    out["required"] = required_thrust(ac, aero, perf, stab)
    out["sensitivity"] = offset_sensitivity(ac, aero, perf, stab)
    rail_rows = []
    for L in sorted({0.0, 1.0, 2.0, lc.rail_length_m, 4.0, 6.0}):
        r = LaunchSim(_with(ac, rail_length_m=L), aero, perf, stab).run(dt=0.008)
        rail_rows.append({"rail_length_m": L, "V_exit_kt": r["rail_exit"]["V_kt"],
                          "sink_m": r["sink_below_exit_m"], "alpha_max_deg": r["alpha_max_deg"], "ok": r["ok"]})
    out["rail_study"] = rail_rows
    return out
