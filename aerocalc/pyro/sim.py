"""Движение самолёта при пиротехническом старте (продольная плоскость, 3 степени свободы).

Участки:
1. Движение по направляющей на двух опорах (ползунах): трение, нормальные реакции
   опор из уравнений равновесия сил и моментов.
2. «Клевок» (tip-off): передняя опора сошла, задняя ещё на направляющей — поворот вокруг
   задней опоры под действием веса, аэродинамики и тяги.
3. Свободный полёт: x, z, Vx, Vz, θ, q в земных осях (нулевая начальная скорость допустима),
   воздушная скорость с учётом ветра.

Силы: тяга ускорителя (кривая по времени, наклон, смещение и перекос линии тяги), тяга маршевого
двигателя, подъёмная сила CL(α) с закритикой, сопротивление, моменты Cmα, Cmq, Cmδв, смещение
центра масс от ускорителя, выгорание топлива и сброс корпуса, автопилот тангажа с ограничением α.
"""
from __future__ import annotations

import math

import numpy as np

from ..atmosphere import isa
from ..units import G0, KT
from .motor import Thrust

COLS = ["t", "x", "z", "V", "Va", "theta", "alpha", "gamma", "nx", "nz", "de", "mass", "Tb", "Te", "q",
        "phase", "N_front", "N_rear"]
PHASE_RU = {0: "направляющая", 1: "сход передней опоры", 2: "свободный полёт"}


def estimate_iyy(a) -> float:
    return a.Iyy_kgm2 if a.Iyy_kgm2 > 0 else a.mass_kg * (a.length_m * 0.38 / 2) ** 2 * 1.4


class Simulator:
    def __init__(self, cfg, curve: dict, *, thrust_scale: float = 1.0, time_scale: float = 1.0,
                 overrides: dict | None = None):
        o = overrides or {}
        self.cfg = cfg
        a, m, ln, env = cfg.aircraft, cfg.motor, cfg.launcher, cfg.environment
        self.a, self.m, self.ln = a, m, ln
        self.rho = isa(env.altitude_m).rho
        self.hw = o.get("headwind_ms", env.headwind_ms)
        self.th = Thrust(curve, m.count, thrust_scale, time_scale)
        self.mp = curve["propellant_kg"] * m.count
        self.m_ac = a.mass_kg * o.get("mass_factor", 1.0)
        self.m_case = m.case_mass_kg * m.count
        self.S, self.c = a.wing_area_m2, a.mac_m
        self.iw = math.radians(a.wing_incidence_deg)
        self.a0 = math.radians(a.alpha0_deg)
        self.cla = a.CL_alpha
        self.clmax = a.CLmax
        self.a_st = math.radians(a.alpha_stall_deg) if a.alpha_stall_deg else self.a0 + a.CLmax / a.CL_alpha + math.radians(2)
        self.cma = a.Cm_alpha * o.get("cma_factor", 1.0)
        self.offset = o.get("offset_m", m.offset_m)
        self.mis = math.radians(o.get("misalignment_deg", m.misalignment_deg))
        self.b_ang = math.radians(m.angle_deg) + self.mis
        self.Iyy0 = estimate_iyy(a) * o.get("mass_factor", 1.0)
        self.de_max = math.radians(a.elevator_max_deg)
        self.vs = math.sqrt(2 * self.m_ac * G0 / (self.rho * self.S * self.clmax))
        self.v_safe = cfg.requirements.min_speed_factor * self.vs
        v_tr = a.trim_speed_ms if a.trim_speed_ms > 0 else self.v_safe
        cl_tr = self.m_ac * G0 / (0.5 * self.rho * v_tr**2 * self.S)
        self.Cm0 = -self.cma * (self.a0 + cl_tr / self.cla)
        self.a_lim = self.a_st - math.radians(cfg.requirements.alpha_margin_deg)

    # ------------------------------------------------------------ модель
    def mass_state(self, t):
        """(масса, смещение ЦМ вперёд, Iyy)."""
        b = self.th.burned(t)
        attached = t < self.th.tb + self.m.jettison_delay_s
        mb = (self.m_case + self.mp * (1 - b)) if attached else 0.0
        M = self.m_ac + mb
        dx = mb * self.m.x_from_cg_m / M
        I = self.Iyy0 + mb * self.m.x_from_cg_m**2
        return M, dx, I

    def CL(self, a):
        a0, cla, clm, ast = self.a0, self.cla, self.clmax, self.a_st
        lin = cla * (a - a0)
        if a <= ast:
            d = 2 * (ast - a0 - clm / cla)
            ak = ast - d
            return lin if a < ak or d <= 0 else clm - cla / (2 * d) * (ast - a) ** 2
        if a < -0.35:
            return -0.8 * clm
        fp = 1.1 * math.sin(2 * a)
        return min(fp + (clm - fp) * math.exp(-(a - ast) / math.radians(3)), clm)

    def forces(self, t, vx, vz, th, q, de):
        """Силы (без веса) в земных осях и момент относительно ЦМ."""
        a, m = self.a, self.m
        ux, uz = vx + self.hw, vz
        Va = math.hypot(ux, uz)
        gam = math.atan2(uz, ux) if Va > 0.3 else th
        al = th - gam + self.iw
        qd = 0.5 * self.rho * Va * Va
        cl = self.CL(al) + a.CL_de * de
        cd = a.CD0 + a.k_induced * cl * cl
        if abs(al) > self.a_st:
            cd += 1.2 * math.sin(abs(al) - self.a_st) ** 2
        L, D = qd * self.S * cl, qd * self.S * cd
        Tb = self.th(t)
        Te = max(a.engine_thrust_static_N + a.engine_thrust_slope_Ns_m * Va, 0.0) if a.engine_on else 0.0
        bt = th + self.b_ang
        Fx = -D * math.cos(gam) - L * math.sin(gam) + Tb * math.cos(bt) + Te * math.cos(th)
        Fz = -D * math.sin(gam) + L * math.cos(gam) + Tb * math.sin(bt) + Te * math.sin(th)
        _, dx, _ = self.mass_state(t)
        Cm = self.Cm0 + self.cma * al + a.Cm_q * q * self.c / (2 * max(Va, 1.0)) + a.Cm_de * de - cl * dx / self.c
        # момент тяги: смещение линии тяги + перекос (плечо по оси от ЦМ)
        My = qd * self.S * self.c * Cm + Tb * (self.offset + math.sin(self.mis) * m.x_from_cg_m) \
            + Te * a.engine_offset_m
        return Fx, Fz, My, {"Va": Va, "gamma": gam, "alpha": al, "Tb": Tb, "Te": Te, "CL": cl}

    def elevator(self, t, th, q, al, th_cmd, engaged):
        c = self.cfg.control
        if not (c.autopilot and engaged):
            return 0.0
        de = c.k_theta * (th - th_cmd) + c.k_q * q
        if c.alpha_limiter and al > self.a_lim:
            de += 2.0 * (al - self.a_lim)
        return float(np.clip(de, -self.de_max, self.de_max))

    # ------------------------------------------------------------ интегрирование
    def run(self, dt: float = 0.004, T: float | None = None, history: bool = True) -> dict:
        cfg, ln = self.cfg, self.ln
        T = cfg.sim_time_s if T is None else T
        gr = math.radians(ln.angle_deg)
        er = np.array([math.cos(gr), math.sin(gr)])
        nr = np.array([-math.sin(gr), math.cos(gr)])
        th0 = gr + math.radians(ln.mount_incidence_deg)
        th_cmd = math.radians(cfg.control.pitch_hold_deg) if cfg.control.pitch_hold_deg else th0
        L = max(ln.rail_length_m, 0.0)
        span = ln.shoe_front_m - ln.shoe_rear_m
        s_front = max(L - span, 0.0)            # ход до схода передней опоры
        d_rear = -ln.shoe_rear_m                # ЦМ впереди задней опоры на d_rear
        z0 = ln.height_m - L * math.sin(gr)
        mu = ln.friction

        # состояние на направляющей: s, v, θ, q (q ≠ 0 только при «клевке»)
        s = v = 0.0
        th, q = th0, 0.0
        phase = 0 if L > 0 else 2
        st = np.array([0.0, z0, 0.0, 0.0, th0, 0.0])
        t = 0.0
        H = []
        ev = {"t_front_off": 0.0 if L == 0 else None, "t_exit": 0.0 if L == 0 else None}
        engaged_at = None
        Nf_max = Nr_max = 0.0
        crashed = False
        jett = None

        def rail_rhs(t, s, v, th, q, ph):
            M, dx, I = self.mass_state(t)
            Fx, Fz, My, info = self.forces(t, v * er[0], v * er[1], th, q, 0.0)
            F = np.array([Fx, Fz - M * G0])
            Fn, Ft = float(F @ nr), float(F @ er)
            if ph == 0:
                N = -Fn
                fr = mu * abs(N)
                acc = (Ft - fr) / M
                if v <= 1e-9 and acc < 0:
                    acc = 0.0
                Nf = (-My - N * ln.shoe_rear_m) / span if span > 0 else N
                return acc, 0.0, (Nf, N - Nf), info, M
            # клевок: поворот вокруг задней опоры
            bz = np.array([-math.sin(th), math.cos(th)])
            Mr = My + d_rear * float(F @ bz)
            qdot = Mr / (I + M * d_rear**2)
            N = -Fn
            acc = (Ft - mu * abs(N)) / M
            return acc, qdot, (0.0, N), info, M

        while t <= T + 1e-9:
            M, dx, I = self.mass_state(t)
            if phase < 2:
                acc, qdot, (Nf, Nr), info, _ = rail_rhs(t, s, v, th, q, phase)
                Nf_max, Nr_max = max(Nf_max, abs(Nf)), max(Nr_max, abs(Nr))
                pos = np.array([s * er[0], z0 + s * er[1]])
                vel = v * er
                nx = acc / G0 + math.sin(gr)
                nz = math.cos(gr)
                de = 0.0
                cur_th, cur_q = th, q
            else:
                eng = engaged_at is not None and t >= engaged_at
                Fx, Fz, My, info = self.forces(t, st[2], st[3], st[4], st[5], 0.0)
                de = self.elevator(t, st[4], st[5], info["alpha"], th_cmd, eng)
                Fx, Fz, My, info = self.forces(t, st[2], st[3], st[4], st[5], de)
                bx = np.array([math.cos(st[4]), math.sin(st[4])])
                bz = np.array([-math.sin(st[4]), math.cos(st[4])])
                f = np.array([Fx, Fz]) / (M * G0)
                nx, nz = float(f @ bx), float(f @ bz)
                pos, vel = st[:2], st[2:4]
                Nf = Nr = 0.0
                cur_th, cur_q = st[4], st[5]
            V = float(np.hypot(*vel))
            if history:
                H.append([t, pos[0], pos[1], V, info["Va"], math.degrees(cur_th), math.degrees(info["alpha"]),
                          math.degrees(math.atan2(vel[1], vel[0])) if V > 0.3 else math.degrees(cur_th),
                          nx, nz, math.degrees(de), M, info["Tb"], info["Te"], math.degrees(cur_q), phase, Nf, Nr])
            else:
                H.append([t, pos[0], pos[1], V, info["Va"], math.degrees(cur_th), math.degrees(info["alpha"]), 0.0,
                          nx, nz, 0.0, M, info["Tb"], 0.0, 0.0, phase, 0.0, 0.0])
            if jett is None and t >= self.th.tb + self.m.jettison_delay_s and self.m_case > 0:
                jett = {"t": t, "x": float(pos[0]), "z": float(pos[1]), "vx": float(vel[0]), "vz": float(vel[1])}
            if t >= T:
                break
            if phase < 2:
                # RK2 (средняя точка) для s, v, θ, q
                a1, q1, *_ = rail_rhs(t, s, v, th, q, phase)
                a2, q2, *_ = rail_rhs(t + dt / 2, s + v * dt / 2, v + a1 * dt / 2, th + q * dt / 2,
                                      q + q1 * dt / 2, phase)
                s += (v + a1 * dt / 2) * dt
                v += a2 * dt
                th += (q + q1 * dt / 2) * dt
                q += q2 * dt
                t += dt
                if phase == 0 and s >= s_front:
                    phase = 1
                    ev["t_front_off"] = t
                if phase == 1 and s >= L:
                    phase = 2
                    # положение ЦМ: поворот вокруг задней опоры смещает ЦМ по нормали
                    dth = th - th0
                    p_rear = np.array([L * er[0], z0 + L * er[1]]) - d_rear * np.array([math.cos(th0), math.sin(th0)])
                    pc = p_rear + d_rear * np.array([math.cos(th), math.sin(th)])
                    vc = v * er + q * d_rear * np.array([-math.sin(th), math.cos(th)])
                    st = np.array([pc[0], pc[1], vc[0], vc[1], th, q])
                    ev.update({"t_exit": t, "V_exit": float(np.hypot(*vc)), "q_exit_deg_s": math.degrees(q),
                               "tipoff_deg": math.degrees(dth), "z_exit": float(pc[1])})
                    engaged_at = t + self.cfg.control.engage_delay_s
            else:
                if ev.get("V_exit") is None:
                    ev.update({"t_exit": t, "V_exit": float(np.hypot(st[2], st[3])), "q_exit_deg_s": 0.0,
                               "tipoff_deg": 0.0, "z_exit": float(st[1])})
                    engaged_at = t + self.cfg.control.engage_delay_s

                def rhs(tt, y):
                    Mm, _, Ii = self.mass_state(tt)
                    eng = engaged_at is not None and tt >= engaged_at
                    _, _, _, inf = self.forces(tt, y[2], y[3], y[4], y[5], 0.0)
                    d_ = self.elevator(tt, y[4], y[5], inf["alpha"], th_cmd, eng)
                    fx, fz, my, _ = self.forces(tt, y[2], y[3], y[4], y[5], d_)
                    return np.array([y[2], y[3], fx / Mm, fz / Mm - G0, y[5], my / Ii])
                k1 = rhs(t, st)
                k2 = rhs(t + dt / 2, st + dt / 2 * k1)
                k3 = rhs(t + dt / 2, st + dt / 2 * k2)
                k4 = rhs(t + dt, st + dt * k3)
                st = st + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                t += dt
                if st[1] <= 0.0:
                    crashed = True
                    H.append(H[-1][:])
                    H[-1][0], H[-1][2] = t, 0.0
                    break
        res = self._evaluate(np.array(H), ev, crashed, th_cmd, Nf_max, Nr_max)
        res["case_release"] = jett
        if not history:
            res.pop("history")
        return res

    # ------------------------------------------------------------ оценка
    def _evaluate(self, H, ev, crashed, th_cmd, Nf_max, Nr_max) -> dict:
        req = self.cfg.requirements
        t = H[:, 0]
        tb = self.th.tb
        i_b = min(int(np.searchsorted(t, tb)), len(H) - 1)
        free = H[H[:, 15] == 2]
        t_exit = ev.get("t_exit") or 0.0
        after = H[t >= t_exit]
        vs_t = self.vs * np.sqrt(np.minimum(H[:, 11], self.m_ac) / self.m_ac)
        ratio = H[:, 4] / vs_t
        post = t >= max(tb, t_exit)
        V_b = float(H[i_b, 4])
        nxm = float(H[:, 8].max())
        a_max = float(free[:, 6].max()) if len(free) else float(H[:, 6].max())
        th_dev = float(np.abs(free[:, 5] - math.degrees(th_cmd)).max()) if len(free) else 0.0
        h_min = float(after[:, 2].min()) if len(after) else float(H[0, 2])
        v_min_post = float(ratio[post].min()) if post.any() else float("nan")
        checks = [
            ("Нет касания земли", not crashed and h_min >= req.min_height_m,
             f"мин. высота {h_min:.2f} м (треб. ≥ {req.min_height_m:.1f})"),
            ("Скорость к выгоранию ≥ k·VS", V_b >= self.v_safe,
             f"{V_b / KT:.1f} kt при требуемой {self.v_safe / KT:.1f} kt"),
            ("Продольная перегрузка", nxm <= req.n_x_max, f"{nxm:.2f} (доп. {req.n_x_max:.1f})"),
            ("Угол атаки с запасом до сваливания", a_max <= math.degrees(self.a_st) - req.alpha_margin_deg,
             f"{a_max:.1f}° при α св = {math.degrees(self.a_st):.1f}°"),
            ("Нет сваливания после выгорания", not (v_min_post < 1.0), f"мин. V/VS = {v_min_post:.2f}"),
            ("Отклонение по тангажу", th_dev <= req.max_theta_dev_deg,
             f"{th_dev:.1f}° (доп. {req.max_theta_dev_deg:.0f}°)"),
        ]
        ok = all(c[1] for c in checks)
        end = H[-1]
        idx = np.linspace(0, len(H) - 1, min(len(H), 600)).astype(int)
        return {
            "ok": ok, "crashed": crashed, "checks": [{"name": n, "ok": bool(o), "value": v} for n, o, v in checks],
            "launch_mass_kg": float(H[0, 11]), "VS_kt": self.vs / KT, "V_safe_kt": self.v_safe / KT,
            "alpha_stall_deg": math.degrees(self.a_st),
            "front_shoe_off_s": ev.get("t_front_off"), "exit": {
                "t_s": t_exit, "V_kt": (ev.get("V_exit") or 0.0) / KT, "V_over_VS": (ev.get("V_exit") or 0.0) / self.vs,
                "pitch_rate_deg_s": ev.get("q_exit_deg_s", 0.0), "tipoff_deg": ev.get("tipoff_deg", 0.0)},
            "burnout": {"t_s": tb, "V_kt": V_b / KT, "V_over_VS": V_b / self.vs, "h_m": float(H[i_b, 2]),
                        "x_m": float(H[i_b, 1])},
            "n_x_max": nxm, "n_z_range": [float(H[:, 9].min()), float(H[:, 9].max())],
            "alpha_max_deg": a_max, "theta_cmd_deg": math.degrees(th_cmd), "theta_dev_deg": th_dev,
            "min_height_m": h_min, "sink_m": max(float(ev.get("z_exit") or H[0, 2]) - h_min, 0.0),
            "min_V_over_VS_post": v_min_post,
            "shoe_load_max_N": {"front": Nf_max, "rear": Nr_max},
            "end": {"t_s": float(end[0]), "V_kt": float(end[3]) / KT, "h_m": float(end[2]), "x_m": float(end[1]),
                    "gamma_deg": float(end[7])},
            "history": {c: H[idx, i].tolist() for i, c in enumerate(COLS)},
        }


def case_trajectory(cfg, rel: dict, dt: float = 0.01) -> dict | None:
    """Падение сброшенного корпуса ускорителя (баллистика с сопротивлением)."""
    if not rel:
        return None
    m = cfg.motor
    rho = isa(cfg.environment.altitude_m).rho
    A = 0.7 * m.case_diameter_m * m.case_length_m
    k = 0.5 * rho * m.case_cd * A / max(m.case_mass_kg, 1e-3)
    hw = cfg.environment.headwind_ms
    x, z, vx, vz = rel["x"], rel["z"], rel["vx"], rel["vz"]
    t = 0.0
    pts = [(x, z)]
    while z > 0 and t < 60:
        ux = vx + hw
        V = math.hypot(ux, vz)
        ax, az = -k * V * ux, -k * V * vz - G0
        vx += ax * dt
        vz += az * dt
        x += vx * dt
        z += vz * dt
        t += dt
        pts.append((x, max(z, 0.0)))
    return {"impact_x_m": x, "flight_time_s": t, "impact_speed_ms": math.hypot(vx, vz),
            "impact_energy_J": 0.5 * m.case_mass_kg * (vx * vx + vz * vz), "release": rel,
            "path": pts[:: max(1, len(pts) // 200)]}
