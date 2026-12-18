"""Движение самолёта при пиротехническом старте.

Продольное движение (3 степени свободы) и боковое (линеаризованная аэродинамика, нелинейная
кинематика: скольжение, крен, рысканье, боковое смещение).

Участки:
1. Движение по направляющей на двух опорах (ползунах): трение, нормальные реакции опор
   из уравнений сил и моментов; боковые реакции от бокового ветра и разнотяга.
2. «Клевок» (tip-off): передняя опора сошла, задняя ещё на направляющей — поворот вокруг задней опоры.
3. Свободный полёт: x, z, Vx, Vz, θ, q и v, p, r, φ, ψ, y; воздушная скорость с учётом ветра.

Силы: связка ускорителей (кривая тяги, разнотяг, отказ, задержка воспламенения, наклон, смещение и
перекос линии тяги в обеих плоскостях), маршевый двигатель, CL(α) с закритикой, сопротивление,
моменты Cmα, Cmq, Cmδв и боковые производные, смещение ЦМ от ускорителя, выгорание топлива и
сброс корпусов, автопилот тангажа (с ограничением α), крена и курса.
"""
from __future__ import annotations

import math

import numpy as np

from ..atmosphere import isa
from ..units import G0, KT
from .engine import EngineModel
from .motor import BoosterSet

COLS = ["t", "x", "z", "V", "Va", "theta", "alpha", "gamma", "nx", "nz", "de", "mass", "Tb", "Te", "q",
        "phase", "N_front", "N_rear", "phi", "beta", "psi", "y", "da", "dr"]
PHASE_RU = {0: "направляющая", 1: "сход передней опоры", 2: "свободный полёт"}
BETA_LIM = 0.45                     # ограничение линейной области по скольжению, рад


def estimate_iyy(a) -> float:
    return a.Iyy_kgm2 if a.Iyy_kgm2 > 0 else a.mass_kg * (a.length_m * 0.38 / 2) ** 2 * 1.4


def estimate_ixx_izz(a) -> tuple[float, float]:
    ixx = a.Ixx_kgm2 if a.Ixx_kgm2 > 0 else a.mass_kg * (a.span_m * 0.25 / 2) ** 2
    izz = a.Izz_kgm2 if a.Izz_kgm2 > 0 else a.mass_kg * ((a.span_m + a.length_m) / 2 * 0.39 / 2) ** 2
    return ixx, izz


def air_density(env) -> float:
    at = isa(env.altitude_m)
    if env.air_temperature_C is None:
        return at.rho
    return at.p / (287.05 * (env.air_temperature_C + 273.15))


class Simulator:
    def __init__(self, cfg, curve: dict, *, thrust_scale: float = 1.0, time_scale: float = 1.0,
                 overrides: dict | None = None):
        o = overrides or {}
        self.cfg = cfg
        a, m, ln, env = cfg.aircraft, cfg.motor, cfg.launcher, cfg.environment
        self.a, self.m, self.ln = a, m, ln
        self.rho = air_density(env)
        self.hw = o.get("headwind_ms", env.headwind_ms)
        self.cw = o.get("crosswind_ms", env.crosswind_ms)
        n = m.count
        ys = [m.y_spacing_m / 2, -m.y_spacing_m / 2] if n == 2 else [0.0] * n
        scales = list(o.get("scales", [1.0] * n))
        imb = o.get("imbalance", 0.0)
        if n >= 2 and imb:
            scales[0] *= 1 + imb / 2
            scales[1] *= 1 - imb / 2
        self.th = BoosterSet(curve, n, thrust_scale, time_scale, scales, o.get("delays"), ys)
        self.engine_on = o.get("engine_on", a.engine_on)
        self.eng = EngineModel(cfg, self.rho, env.altitude_m, self.engine_on)
        self.m_ac = a.mass_kg * o.get("mass_factor", 1.0)
        self.m_case = m.case_mass_kg * n
        self.S, self.c, self.b = a.wing_area_m2, a.mac_m, a.span_m
        self.iw = math.radians(a.wing_incidence_deg)
        self.a0 = math.radians(a.alpha0_deg)
        self.cla = a.CL_alpha
        self.clmax = a.CLmax
        self.a_st = math.radians(a.alpha_stall_deg) if a.alpha_stall_deg else self.a0 + a.CLmax / a.CL_alpha + math.radians(2)
        self.cma = a.Cm_alpha * o.get("cma_factor", 1.0)
        self.offset = o.get("offset_m", m.offset_m)
        self.mis = math.radians(o.get("misalignment_deg", m.misalignment_deg))
        self.mis_lat = math.radians(o.get("misalignment_lat_deg", m.misalignment_lat_deg))
        self.b_ang = math.radians(m.angle_deg) + self.mis
        self.Iyy0 = estimate_iyy(a) * o.get("mass_factor", 1.0)
        ixx, izz = estimate_ixx_izz(a)
        self.Ixx, self.Izz = ixx * o.get("mass_factor", 1.0), izz * o.get("mass_factor", 1.0)
        self.de_max = math.radians(a.elevator_max_deg)
        self.da_max = math.radians(a.aileron_max_deg)
        self.dr_max = math.radians(a.rudder_max_deg)
        self.vs = math.sqrt(2 * self.m_ac * G0 / (self.rho * self.S * self.clmax))
        self.v_safe = cfg.requirements.min_speed_factor * self.vs
        v_tr = a.trim_speed_ms if a.trim_speed_ms > 0 else self.v_safe
        cl_tr = self.m_ac * G0 / (0.5 * self.rho * v_tr**2 * self.S)
        self.Cm0 = -self.cma * (self.a0 + cl_tr / self.cla)
        self.a_lim = self.a_st - math.radians(cfg.requirements.alpha_margin_deg)

    # ------------------------------------------------------------ модель
    def mass_state(self, t):
        """(масса, смещение ЦМ вперёд, Iyy)."""
        attached = t < self.th.tb + self.m.jettison_delay_s
        mb = (self.m_case + self.th.propellant_left(t)) if attached else 0.0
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
        fp = 1.1 * math.sin(2 * a)
        return min(fp + (clm - fp) * math.exp(-(a - ast) / math.radians(3)), clm)

    def forces(self, t, vx, vz, th, q, de):
        """Продольные силы (без веса) в земных осях и момент тангажа относительно ЦМ."""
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
        Tb = self.th(t) * math.cos(self.mis_lat)
        Te = self.eng.thrust(Va)
        bt = th + self.b_ang
        et = th + self.eng.tau
        Fx = -D * math.cos(gam) - L * math.sin(gam) + Tb * math.cos(bt) + Te * math.cos(et)
        Fz = -D * math.sin(gam) + L * math.cos(gam) + Tb * math.sin(bt) + Te * math.sin(et)
        _, dx, _ = self.mass_state(t)
        Cm = self.Cm0 + self.cma * al + a.Cm_q * q * self.c / (2 * max(Va, 1.0)) + a.Cm_de * de - cl * dx / self.c
        My = qd * self.S * self.c * Cm + Tb * (self.offset + math.sin(self.mis) * m.x_from_cg_m) \
            + self.eng.pitch_moment(Te) + self.eng.slipstream_dq(Te) * self.S * self.c * a.Cm_de * de
        return Fx, Fz, My, {"Va": Va, "gamma": gam, "alpha": al, "Tb": Tb, "Te": Te, "CL": cl, "qd": qd}

    def lateral(self, t, y, u, Va, qd, th, engaged):
        """Производные бокового движения: y = [v, p, r, φ, ψ, yлат]."""
        a = self.a
        v, p, r, phi, psi, _ = y
        V = max(Va, 1.0)
        v_air = v - self.cw * math.cos(psi)
        beta = math.atan2(v_air, V)
        bc = max(min(beta, BETA_LIM), -BETA_LIM)
        c = self.cfg.control
        if c.autopilot and engaged:
            da = max(min(-(c.k_phi * phi + c.k_p * p), self.da_max), -self.da_max)
            dr = max(min(c.k_r * r + c.k_psi * psi, self.dr_max), -self.dr_max)
        else:
            da = dr = 0.0
        b2v = self.b / (2 * V)
        Tb = self.th(t)
        Fy_t = Tb * math.sin(self.mis_lat)
        Y = qd * self.S * (a.CY_beta * bc + a.CY_dr * dr) + Fy_t
        L = qd * self.S * self.b * (a.Cl_beta * bc + a.Cl_p * p * b2v + a.Cl_r * r * b2v + a.Cl_da * da + a.Cl_dr * dr)
        N = qd * self.S * self.b * (a.Cn_beta * bc + a.Cn_p * p * b2v + a.Cn_r * r * b2v + a.Cn_da * da
                                     + a.Cn_dr * dr) + self.th.yaw_moment(t) + self.m.x_from_cg_m * Fy_t \
            + self.eng.slipstream_dq(self.eng.thrust(Va)) * self.S * self.b * a.Cn_dr * dr
        L += self.eng.roll_moment()
        M, _, _ = self.mass_state(t)
        cth = max(math.cos(th), 0.2)
        dv = Y / M + G0 * cth * math.sin(phi) - u * r
        return np.array([dv, L / self.Ixx, N / self.Izz, p,
                         r / cth, u * math.sin(psi) + v * math.cos(psi)]), beta, da, dr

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
        s_front = max(L - span, 0.0)
        d_rear = -ln.shoe_rear_m
        z0 = ln.height_m - L * math.sin(gr)
        mu = ln.friction

        s = v = 0.0
        th, q = th0, 0.0
        phase = 0 if L > 0 else 2
        st = np.array([0.0, z0, 0.0, 0.0, th0, 0.0] + [0.0] * 6)
        t = 0.0
        H = []
        ev = {"t_front_off": 0.0 if L == 0 else None, "t_exit": 0.0 if L == 0 else None}
        engaged_at = None if L > 0 else cfg.control.engage_delay_s
        Nf_max = Nr_max = Nlat_max = 0.0
        crashed = False
        jett = None

        def rail_rhs(t, s, v, th, q, ph):
            M, dx, I = self.mass_state(t)
            Fx, Fz, My, info = self.forces(t, v * er[0], v * er[1], th, q, 0.0)
            F = np.array([Fx, Fz - M * G0])
            Fn, Ft = float(F @ nr), float(F @ er)
            # боковая сила на направляющую: ветер + перекос тяги
            Va = info["Va"]
            beta = math.atan2(-self.cw, max(Va, 0.5))
            Ylat = info["qd"] * self.S * self.a.CY_beta * max(min(beta, BETA_LIM), -BETA_LIM) \
                + self.th(t) * math.sin(self.mis_lat)
            if ph == 0:
                N = -Fn
                fr = mu * (abs(N) + abs(Ylat))
                acc = (Ft - fr) / M
                if v <= 1e-9 and acc < 0:
                    acc = 0.0
                Nf = (-My - N * ln.shoe_rear_m) / span if span > 0 else N
                return acc, 0.0, (Nf, N - Nf, Ylat), info, M
            bz = np.array([-math.sin(th), math.cos(th)])
            Mr = My + d_rear * float(F @ bz)
            qdot = Mr / (I + M * d_rear**2)
            N = -Fn
            acc = (Ft - mu * (abs(N) + abs(Ylat))) / M
            return acc, qdot, (0.0, N, Ylat), info, M

        def free_rhs(tt, y):
            Mm, _, Ii = self.mass_state(tt)
            eng = engaged_at is not None and tt >= engaged_at
            _, _, _, inf = self.forces(tt, y[2], y[3], y[4], y[5], 0.0)
            d_ = self.elevator(tt, y[4], y[5], inf["alpha"], th_cmd, eng)
            fx, fz, my, inf = self.forces(tt, y[2], y[3], y[4], y[5], d_)
            u = math.hypot(y[2], y[3])
            lat, _, _, _ = self.lateral(tt, y[6:], u, inf["Va"], inf["qd"], y[4], eng)
            return np.concatenate([[y[2], y[3], fx / Mm, fz / Mm - G0, y[5], my / Ii], lat])

        while t <= T + 1e-9:
            M, dx, I = self.mass_state(t)
            beta = da = dr = 0.0
            if phase < 2:
                acc, qdot, (Nf, Nr, Yl), info, _ = rail_rhs(t, s, v, th, q, phase)
                Nf_max, Nr_max, Nlat_max = max(Nf_max, abs(Nf)), max(Nr_max, abs(Nr)), max(Nlat_max, abs(Yl))
                pos = np.array([s * er[0], z0 + s * er[1]])
                vel = v * er
                nx = acc / G0 + math.sin(gr)
                nz = math.cos(gr)
                de = 0.0
                cur_th, cur_q = th, q
                lat = [0.0] * 6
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
                lat = st[6:]
                _, beta, da, dr = self.lateral(t, lat, math.hypot(*vel), info["Va"], info["qd"], st[4], eng)
            V = float(np.hypot(*vel))
            H.append([t, pos[0], pos[1], V, info["Va"], math.degrees(cur_th), math.degrees(info["alpha"]),
                      math.degrees(math.atan2(vel[1], vel[0])) if V > 0.3 else math.degrees(cur_th),
                      nx, nz, math.degrees(de), M, info["Tb"], info["Te"], math.degrees(cur_q), phase, Nf, Nr,
                      math.degrees(lat[3]), math.degrees(beta), math.degrees(lat[4]), lat[5],
                      math.degrees(da), math.degrees(dr)])
            if jett is None and t >= self.th.tb + self.m.jettison_delay_s and self.m_case > 0:
                jett = {"t": t, "x": float(pos[0]), "z": float(pos[1]), "vx": float(vel[0]), "vz": float(vel[1]),
                        "theta": float(cur_th)}
            if t >= T:
                break
            if phase < 2:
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
                    dth = th - th0
                    p_rear = np.array([L * er[0], z0 + L * er[1]]) - d_rear * np.array([math.cos(th0), math.sin(th0)])
                    pc = p_rear + d_rear * np.array([math.cos(th), math.sin(th)])
                    vc = v * er + q * d_rear * np.array([-math.sin(th), math.cos(th)])
                    st = np.array([pc[0], pc[1], vc[0], vc[1], th, q] + [0.0] * 6)
                    ev.update({"t_exit": t, "V_exit": float(np.hypot(*vc)), "q_exit_deg_s": math.degrees(q),
                               "tipoff_deg": math.degrees(dth), "z_exit": float(pc[1])})
                    engaged_at = t + cfg.control.engage_delay_s
            else:
                if ev.get("V_exit") is None:
                    ev.update({"t_exit": t, "V_exit": float(np.hypot(st[2], st[3])), "q_exit_deg_s": 0.0,
                               "tipoff_deg": 0.0, "z_exit": float(st[1])})
                k1 = free_rhs(t, st)
                k2 = free_rhs(t + dt / 2, st + dt / 2 * k1)
                k3 = free_rhs(t + dt / 2, st + dt / 2 * k2)
                k4 = free_rhs(t + dt, st + dt * k3)
                st = st + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                t += dt
                if st[1] <= 0.0:
                    crashed = True
                    H.append(H[-1][:])
                    H[-1][0], H[-1][2] = t, 0.0
                    break
        res = self._evaluate(np.array(H), ev, crashed, th_cmd, Nf_max, Nr_max, Nlat_max)
        res["case_release"] = jett
        if not history:
            res.pop("history")
        return res

    # ------------------------------------------------------------ оценка
    def _evaluate(self, H, ev, crashed, th_cmd, Nf_max, Nr_max, Nlat_max) -> dict:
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
        flying = free[free[:, 4] >= vs_t[H[:, 15] == 2]] if len(free) else free
        phi_max = float(np.abs(free[:, 18]).max()) if len(free) else 0.0
        beta_max = float(np.abs(flying[:, 19]).max()) if len(flying) else 0.0
        beta_exit = float(free[0, 19]) if len(free) else 0.0
        psi_max = float(np.abs(free[:, 20]).max()) if len(free) else 0.0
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
            ("Крен", phi_max <= req.max_bank_deg, f"{phi_max:.1f}° (доп. {req.max_bank_deg:.0f}°)"),
            ("Скольжение при V ≥ VS", beta_max <= req.max_sideslip_deg,
             f"{beta_max:.1f}° (доп. {req.max_sideslip_deg:.0f}°), на сходе {beta_exit:+.1f}°"),
        ]
        ok = all(c[1] for c in checks)
        end = H[-1]
        idx = np.linspace(0, len(H) - 1, min(len(H), 600)).astype(int)
        return {
            "ok": ok, "crashed": crashed, "checks": [{"name": n, "ok": bool(o), "value": v} for n, o, v in checks],
            "launch_mass_kg": float(H[0, 11]), "VS_kt": self.vs / KT, "V_safe_kt": self.v_safe / KT,
            "alpha_stall_deg": math.degrees(self.a_st), "air_density": self.rho,
            "front_shoe_off_s": ev.get("t_front_off"), "exit": {
                "t_s": t_exit, "V_kt": (ev.get("V_exit") or 0.0) / KT, "V_over_VS": (ev.get("V_exit") or 0.0) / self.vs,
                "pitch_rate_deg_s": ev.get("q_exit_deg_s", 0.0), "tipoff_deg": ev.get("tipoff_deg", 0.0),
                "beta_deg": beta_exit},
            "burnout": {"t_s": tb, "V_kt": V_b / KT, "V_over_VS": V_b / self.vs, "h_m": float(H[i_b, 2]),
                        "x_m": float(H[i_b, 1])},
            "n_x_max": nxm, "n_z_range": [float(H[:, 9].min()), float(H[:, 9].max())],
            "alpha_max_deg": a_max, "theta_cmd_deg": math.degrees(th_cmd), "theta_dev_deg": th_dev,
            "min_height_m": h_min, "sink_m": max(float(ev.get("z_exit") or H[0, 2]) - h_min, 0.0),
            "min_V_over_VS_post": v_min_post,
            "lateral": {"bank_max_deg": phi_max, "sideslip_max_deg": beta_max, "sideslip_exit_deg": beta_exit,
                        "heading_max_deg": psi_max, "y_end_m": float(end[21]),
                        "aileron_max_deg": float(np.abs(H[:, 22]).max()), "rudder_max_deg": float(np.abs(H[:, 23]).max())},
            "shoe_load_max_N": {"front": Nf_max, "rear": Nr_max, "lateral": Nlat_max},
            "end": {"t_s": float(end[0]), "V_kt": float(end[3]) / KT, "h_m": float(end[2]), "x_m": float(end[1]),
                    "gamma_deg": float(end[7])},
            "history": {c: H[idx, i].tolist() for i, c in enumerate(COLS)},
        }


def case_trajectory(cfg, rel: dict, dt: float = 0.01) -> dict | None:
    """Падение сброшенного корпуса ускорителя (баллистика с сопротивлением, с ветром)."""
    if not rel:
        return None
    m = cfg.motor
    rho = air_density(cfg.environment)
    A = 0.7 * m.case_diameter_m * m.case_length_m
    k = 0.5 * rho * m.case_cd * A / max(m.case_mass_kg, 1e-3)
    hw, cw = cfg.environment.headwind_ms, cfg.environment.crosswind_ms
    th = rel.get("theta", 0.0)
    x = rel["x"] + m.x_from_cg_m * math.cos(th) - m.z_from_cg_m * math.sin(th)
    z = max(rel["z"] + m.x_from_cg_m * math.sin(th) + m.z_from_cg_m * math.cos(th), 0.0)
    vx = rel["vx"] + m.separation_speed_ms * math.sin(th)
    vz = rel["vz"] - m.separation_speed_ms * math.cos(th)
    y = vy = 0.0
    t = 0.0
    pts = [(t, x, z)]
    while z > 0 and t < 60:
        ux, uy = vx + hw, vy - cw
        V = math.sqrt(ux * ux + uy * uy + vz * vz)
        vx += -k * V * ux * dt
        vy += -k * V * uy * dt
        vz += (-k * V * vz - G0) * dt
        x += vx * dt
        y += vy * dt
        z += vz * dt
        t += dt
        pts.append((t, x, max(z, 0.0)))
    return {"impact_x_m": x, "impact_y_m": y, "flight_time_s": t, "impact_speed_ms": math.sqrt(vx * vx + vy * vy + vz * vz),
            "impact_energy_J": 0.5 * m.case_mass_kg * (vx * vx + vy * vy + vz * vz), "release": rel,
            "path": [(p[1], p[2]) for p in pts[:: max(1, len(pts) // 200)]], "path_t": pts}
