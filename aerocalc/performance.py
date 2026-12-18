"""Лётно-технические характеристики: потребная/располагаемая тяга, скорости,
режимы сваливания, скороподъёмность, потолки, область полёта, дальность и
продолжительность, диаграмма «нагрузка–дальность», взлёт и посадка, вираж, планирование."""
from __future__ import annotations

import math

import numpy as np

from .aerodynamics import CONFIGS, Aerodynamics
from .atmosphere import RHO0, isa
from .model import Aircraft, cruise_speed
from .units import FPM, FT, G0, KT, NM


class Performance:
    def __init__(self, ac: Aircraft, aero: Aerodynamics):
        self.ac, self.aero = ac, aero
        self.S = ac.wing.area
        self.p = ac.propulsion

    # ------------------------------------------------------------------ силовая установка
    def thrust(self, V: float, h: float, rating: float = 1.0) -> float:
        """Располагаемая тяга всех двигателей, Н."""
        at = isa(h)
        p = self.p
        if p.type == "turbofan":
            M = V / at.a
            t = p.thrust_static_N * at.sigma**p.lapse_exponent * max(1 - p.mach_lapse * M, 0.1)
            return p.engines * t * rating
        P = self.shaft_power(h) * rating
        A = math.pi * p.prop_diameter**2 / 4
        t_static = (2 * at.rho * A * (0.75 * P / p.engines) ** 2) ** (1 / 3) * p.engines
        return min(self.prop_eta(V) * P / max(V, 1.0), t_static)

    def prop_eta(self, V: float) -> float:
        """КПД винта фиксированного шага: максимум на крейсерской скорости, падает к малым V."""
        x = min(max(V, 1.0) / cruise_speed(self.ac), 1.0)
        return self.p.prop_efficiency * max(2 * x - x * x, 0.05)

    def shaft_power(self, h: float) -> float:
        s = isa(h).sigma
        return self.p.engines * self.p.power_kW * 1e3 * max(s - (1 - s) / 7.55, 0.0)  # Гагг–Феррар

    def fuel_flow(self, D: float, V: float) -> float:
        """Расход топлива, кг/с, при тяге = D. TSFC задаётся в кг/(кгс·ч) ≡ lb/(lbf·h)."""
        p = self.p
        if p.type == "turbofan":
            return p.tsfc_per_hour / 3600 * D / G0
        return p.bsfc_kg_per_kWh * (D * V / self.prop_eta(V)) / 3.6e6

    # ------------------------------------------------------------------ сопротивление
    def drag(self, V, h, W, config="clean", n=1.0):
        at = isa(h)
        q = 0.5 * at.rho * V**2
        CL = n * W * G0 / (q * self.S)
        M = V / at.a
        CD = self.aero.cd(CL, M, h, config)
        return float(q * self.S * CD), float(CL)

    # ------------------------------------------------------------------ скорости сваливания
    def v_stall(self, W, h=0.0, config="clean", n=1.0) -> float:
        rho = isa(h).rho
        return math.sqrt(2 * n * W * G0 / (rho * self.S * self.aero.clmax(config)))

    def stall_table(self) -> dict:
        m = self.ac.mass
        weights = {"OEW+10%": min(m.oew * 1.1, m.mtow), "MLW": m.mlw, "MTOW": m.mtow}
        rows = []
        for cfg in CONFIGS:
            for wn, W in weights.items():
                vs = self.v_stall(W, 0.0, cfg)
                rows.append({"config": cfg, "weight": wn, "mass_kg": W,
                             "vs_eas_kt": vs / KT, "vs_eas_ms": vs,
                             "vs_cruise_alt_tas_kt": self.v_stall(
                                 W, self.ac.operations.cruise_altitude_m, cfg) / KT})
        banks = []
        vs1 = self.v_stall(m.mtow)
        for phi in (0, 15, 30, 45, 60, 70):
            n = 1 / math.cos(math.radians(phi))
            banks.append({"bank_deg": phi, "load_factor": n, "vs_kt": vs1 * math.sqrt(n) / KT})
        return {"table": rows, "bank": banks}

    def v_speeds(self) -> dict:
        """Характерные скорости по CS-23 / CS-25 (EAS, узлы)."""
        m, op = self.ac.mass, self.ac.operations
        vs1 = self.v_stall(m.mtow, 0, "clean")
        vs_to = self.v_stall(m.mtow, 0, "takeoff")
        vs0 = self.v_stall(m.mlw, 0, "landing")
        cs25 = op.certification == "CS-25"
        res = {
            "VS1_clean": vs1, "VS_takeoff": vs_to, "VS0_landing": vs0,
            "VSW_stall_warning": vs1 * op.stall_warning_margin,
            "VR": 1.05 * vs_to if cs25 else 1.1 * vs_to,
            "VLOF": 1.1 * vs_to,
            "V2": 1.13 * vs_to if cs25 else 1.2 * vs_to,
            "VREF": 1.23 * vs0 if cs25 else 1.3 * vs0,
            "VMD_min_drag": self.v_min_drag(m.mtow, 0.0),
            "VMP_min_power": self.v_min_drag(m.mtow, 0.0) / 3**0.25,
            "VMO_VC": op.vmo_kt * KT,
        }
        res["VA_manoeuvre"] = vs1 * math.sqrt(self.n_limit())
        return {k: v / KT for k, v in res.items()}

    def n_limit(self) -> float:
        W_lb = self.ac.mass.mtow / 0.45359237
        n = 2.1 + 24000 / (W_lb + 10000)
        if self.ac.operations.certification == "CS-25":
            return float(min(max(n, 2.5), 3.8))
        return float(min(n, 3.8))

    def v_min_drag(self, W, h, config="clean"):
        rho = isa(h).rho
        cd0 = self.aero.cd0(0.3, h, config)
        return math.sqrt(2 * W * G0 / (rho * self.S)) * (self.aero.K / cd0) ** 0.25

    # ------------------------------------------------------------------ кривые тяги
    def v_limit(self, h: float) -> float:
        """Ограничение по VMO/MMO (истинная), м/с."""
        op = self.ac.operations
        at = isa(h)
        v = op.vmo_kt * KT / math.sqrt(at.sigma)
        if op.mmo > 0:
            v = min(v, op.mmo * at.a)
        return v

    def thrust_curves(self, W, altitudes):
        out = []
        for h in altitudes:
            vs = self.v_stall(W, h)
            V = np.linspace(vs, 1.1 * self.v_limit(h), 120)
            D = np.array([self.drag(v, h, W)[0] for v in V])
            T = np.array([self.thrust(v, h) for v in V])
            out.append({"h_m": h, "V_kt": (V / KT).tolist(), "drag_N": D.tolist(),
                        "thrust_N": T.tolist(), "power_req_kW": (D * V / 1e3).tolist(),
                        "power_av_kW": (T * V / 1e3).tolist()})
        return out

    def excess(self, V, h, W):
        D, _ = self.drag(V, h, W)
        return self.thrust(V, h) - D

    def roc_max(self, h, W):
        """Максимальная вертикальная скорость (м/с) и скорость наивыгоднейшего набора."""
        vs = self.v_stall(W, h)
        V = np.linspace(1.1 * vs, max(self.v_limit(h), 1.2 * vs), 150)
        roc = np.array([self.excess(v, h, W) * v / (W * G0) for v in V])
        i = int(np.argmax(roc))
        return float(roc[i]), float(V[i])

    def speed_range(self, h, W):
        """(Vmin, Vmax) истинные, м/с, на высоте с учётом тяги, сваливания, VMO/MMO; None — нет полёта."""
        vs = self.v_stall(W, h)
        vlim = self.v_limit(h)
        V = np.linspace(vs, max(vlim * 1.25, vs * 1.01), 400)
        ex = np.array([self.excess(v, h, W) for v in V])
        ok = ex >= 0
        if not ok.any():
            return None
        vmin, vmax_thrust = V[ok].min(), V[ok].max()
        return float(vmin), float(min(vmax_thrust, vlim)), float(vmax_thrust)

    def envelope(self, W):
        rows = []
        for h in np.arange(0, 16001, 500.0):
            r = self.speed_range(h, W)
            if r is None:
                break
            at = isa(h)
            rows.append({"h_m": float(h), "vmin_kt": r[0] / KT, "vmax_kt": r[1] / KT,
                         "vmax_thrust_kt": r[2] / KT, "mach_min": r[0] / at.a,
                         "mach_max": r[1] / at.a, "vs_kt": self.v_stall(W, h) / KT})
        return rows

    def climb(self, W):
        rows, t, prev = [], 0.0, None
        ceil_abs = ceil_serv = None
        serv = 100 * FPM if self.p.type == "propeller" else 0.5
        for h in np.arange(0, 16001, 250.0):
            roc, v = self.roc_max(h, W)
            if prev is not None and roc > 0 and prev > 0:
                t += 250.0 / (0.5 * (roc + prev))
            if ceil_serv is None and roc < serv:
                ceil_serv = float(h)
            if roc <= 0:
                ceil_abs = float(h)
                break
            rows.append({"h_m": float(h), "roc_ms": roc, "roc_fpm": roc / FPM, "v_kt": v / KT,
                         "time_min": t / 60})
            prev = roc
        if ceil_abs is None:
            ceil_abs = float(h)
        return {"profile": rows, "ceiling_absolute_m": ceil_abs,
                "ceiling_service_m": ceil_serv if ceil_serv is not None else ceil_abs}

    # ------------------------------------------------------------------ крейсер и дальность
    def cruise_range(self, m0: float, fuel: float, h=None, V=None, steps=200):
        """Численное интегрирование дальности и продолжительности на постоянных H и V."""
        op = self.ac.operations
        h = op.cruise_altitude_m if h is None else h
        V = cruise_speed(self.ac) if V is None else V
        if fuel <= 0:
            return 0.0, 0.0
        dm = fuel / steps
        R = t = 0.0
        m = m0
        for _ in range(steps):
            mm = m - dm / 2
            D, _ = self.drag(V, h, mm)
            ff = self.fuel_flow(D, V)
            dt = dm / ff
            R += V * dt
            t += dt
            m -= dm
        return R, t

    def trip_fuel(self, fuel_loaded: float) -> float:
        op = self.ac.operations
        return fuel_loaded * (1 - op.reserve_fuel_fraction - op.climb_fuel_fraction)

    def payload_range(self):
        m = self.ac.mass
        pts = []
        cases = [("A", m.max_payload, 0.0)]
        fB = min(m.max_fuel, m.mtow - m.oew - m.max_payload)
        cases.append(("B", m.max_payload, fB))
        pC = max(min(m.max_payload, m.mtow - m.oew - m.max_fuel), 0.0)
        cases.append(("C", pC, min(m.max_fuel, m.mtow - m.oew - pC)))
        cases.append(("D", 0.0, min(m.max_fuel, m.mtow - m.oew)))
        for name, pl, fuel in cases:
            m0 = m.oew + pl + fuel
            R, _ = self.cruise_range(m0 - fuel * self.ac.operations.climb_fuel_fraction,
                                     self.trip_fuel(fuel))
            pts.append({"point": name, "payload_kg": pl, "fuel_kg": fuel, "tow_kg": m0,
                        "range_km": R / 1e3, "range_nm": R / NM})
        return pts

    def cruise_point(self):
        op = self.ac.operations
        m = self.ac.mass
        V = cruise_speed(self.ac)
        h = op.cruise_altitude_m
        W = m.mtow - 0.3 * m.max_fuel
        D, CL = self.drag(V, h, W)
        ff = self.fuel_flow(D, V)
        at = isa(h)
        return {"V_tas_kt": V / KT, "mach": V / at.a, "h_m": h, "mass_kg": W, "CL": CL,
                "L_D": W * G0 / D, "drag_N": D, "thrust_available_N": self.thrust(V, h),
                "fuel_flow_kg_h": ff * 3600, "specific_range_km_per_kg": V / ff / 1e3,
                "mach_dd": self.aero.mach_dd(CL)}

    def endurance_best(self):
        m = self.ac.mass
        h = self.ac.operations.cruise_altitude_m
        fuel = self.trip_fuel(m.max_fuel)
        m0 = min(m.mtow, m.oew + m.max_fuel + 0.5 * m.max_payload)
        best = (0, 0)
        for V in np.linspace(self.v_stall(m0, h) * 1.2, cruise_speed(self.ac), 20):
            _, t = self.cruise_range(m0, fuel, h, V, 60)
            if t > best[0]:
                best = (t, V)
        return {"endurance_h": best[0] / 3600, "speed_kt": best[1] / KT}

    # ------------------------------------------------------------------ взлёт/посадка
    def takeoff(self, W=None, h=None):
        op = self.ac.operations
        W = self.ac.mass.mtow if W is None else W
        h = op.field_elevation_m if h is None else h
        at = isa(h)
        cs25 = op.certification == "CS-25"
        h_obst = 35 * FT if cs25 else 50 * FT
        vs = self.v_stall(W, h, "takeoff")
        v_lof = 1.1 * vs
        K = self.aero.k_factor("takeoff", op.wing_height_m)
        cd0 = self.aero.cd0(0.15, h, "takeoff")
        CLg = 0.25 + 0.4 * self.ac.wing.takeoff.dCLmax
        V, s, t, dt = 0.0, 0.0, 0.0, 0.05
        while V < v_lof and t < 300:
            q = 0.5 * at.rho * V**2
            L = q * self.S * CLg
            D = q * self.S * (cd0 + K * CLg**2)
            a = (self.thrust(V, h) - D - op.runway_mu * max(W * G0 - L, 0)) / W
            V += a * dt
            s += V * dt
            t += dt
        # воздушный участок (Raymer)
        v_tr = 1.15 * vs
        R = v_tr**2 / (0.2 * G0)
        Dc, _ = self.drag(v_tr, h, W, "takeoff")
        sin_g = max((self.thrust(v_tr, h) - Dc) / (W * G0), 1e-3)
        gam = math.asin(min(sin_g, 0.5))
        h_tr = R * (1 - math.cos(gam))
        if h_tr >= h_obst:
            s_air = math.sqrt(R**2 - (R - h_obst) ** 2)
        else:
            s_air = R * math.sin(gam) + (h_obst - h_tr) / math.tan(gam)
        return {"ground_roll_m": s, "air_distance_m": s_air, "distance_to_obstacle_m": s + s_air,
                "field_length_m": 1.15 * (s + s_air), "v_lof_kt": v_lof / KT,
                "climb_gradient_pct": 100 * math.tan(gam), "obstacle_m": h_obst}

    def landing(self, W=None, h=None):
        op = self.ac.operations
        W = self.ac.mass.mlw if W is None else W
        h = op.field_elevation_m if h is None else h
        at = isa(h)
        h_obst = 50 * FT
        vs = self.v_stall(W, h, "landing")
        cs25 = op.certification == "CS-25"
        v_a = (1.23 if cs25 else 1.3) * vs
        v_td = 1.15 * vs
        gam = math.radians(3.0)
        R = (1.23 * vs) ** 2 / (0.2 * G0)
        h_f = R * (1 - math.cos(gam))
        s_app = (h_obst - h_f) / math.tan(gam)
        s_flare = R * math.sin(gam)
        s_free = 3.0 * v_td
        cd0 = self.aero.cd0(0.15, h, "landing")
        K = self.aero.k_factor("landing", op.wing_height_m)
        CLg = 0.2
        V, s, dt = v_td, 0.0, 0.05
        rev = op.certification == "CS-25" and self.p.reverse_thrust_fraction > 0
        while V > 0.5:
            q = 0.5 * at.rho * V**2
            L = q * self.S * CLg
            D = q * self.S * (cd0 + K * CLg**2)
            Tr = -self.thrust(V, h) * self.p.reverse_thrust_fraction if rev else 0.0
            a = (Tr - D - op.brake_mu * max(W * G0 - L, 0)) / W
            V += a * dt
            s += max(V, 0) * dt
        total = s_app + s_flare + s_free + s
        return {"approach_m": s_app, "flare_m": s_flare, "free_roll_m": s_free,
                "braking_m": s, "landing_distance_m": total, "field_length_m": total / 0.6,
                "v_app_kt": v_a / KT, "v_td_kt": v_td / KT}

    # ------------------------------------------------------------------ манёвр
    def turn(self, h=None, W=None):
        h = 0.0 if h is None else h
        W = self.ac.mass.mtow if W is None else W
        at = isa(h)
        nlim = self.n_limit()
        rows = []
        vs = self.v_stall(W, h)
        for V in np.linspace(1.05 * vs, self.v_limit(h), 25):
            q = 0.5 * at.rho * V**2
            T = self.thrust(V, h)
            cd0 = self.aero.cd0(V / at.a, h)
            n_th = math.sqrt(max((T / (q * self.S) - cd0) / self.aero.K, 0)) * q * self.S / (W * G0)
            n_cl = q * self.S * self.aero.clmax() / (W * G0)
            n = max(min(n_th, n_cl, nlim), 1.0)
            root = math.sqrt(max(n**2 - 1, 0))
            rows.append({"V_kt": V / KT, "n_sustained": n, "n_lift_limit": min(n_cl, nlim),
                         "bank_deg": math.degrees(math.acos(1 / n)),
                         "turn_rate_deg_s": math.degrees(G0 * root / V),
                         "radius_m": V**2 / (G0 * root) if root > 0 else float("inf")})
        best = max(rows, key=lambda r: r["turn_rate_deg_s"])
        return {"h_m": h, "rows": rows, "max_sustained_turn_rate_deg_s": best["turn_rate_deg_s"],
                "at_speed_kt": best["V_kt"]}

    def glide(self):
        ld, cl = self.aero.ld_max(0.3, 0.0)
        h = self.ac.operations.cruise_altitude_m
        W = self.ac.mass.mtow
        v = math.sqrt(2 * W * G0 / (RHO0 * self.S * cl))
        return {"best_glide_ratio": ld, "glide_angle_deg": math.degrees(math.atan(1 / ld)),
                "best_glide_eas_kt": v / KT, "distance_from_cruise_alt_km": h * ld / 1e3,
                "min_sink_ms_sl": v / ld}

    def run(self) -> dict:
        m = self.ac.mass
        alts = sorted({0.0, round(self.ac.operations.cruise_altitude_m / 2, -2),
                       self.ac.operations.cruise_altitude_m})
        return {
            "v_speeds_kt": self.v_speeds(),
            "stall": self.stall_table(),
            "n_limit": self.n_limit(),
            "thrust_curves": self.thrust_curves(m.mtow, alts),
            "envelope": self.envelope(m.mtow),
            "climb": self.climb(m.mtow),
            "cruise": self.cruise_point(),
            "payload_range": self.payload_range(),
            "endurance": self.endurance_best(),
            "takeoff": self.takeoff(),
            "landing": self.landing(),
            "turn": self.turn(0.0),
            "glide": self.glide(),
        }
