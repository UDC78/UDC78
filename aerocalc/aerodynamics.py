"""Аэродинамика самолёта: CD0 покомпонентно, поляра, волновое сопротивление,
CLα (DATCOM), CLmax по конфигурациям, кривая подъёмной силы с закритикой."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .atmosphere import isa
from .geometry import Planform, zero_lift_angle
from .model import Aircraft
from .vlm import VLM

CONFIGS = ("clean", "takeoff", "landing")
CONFIG_RU = {"clean": "крейсерская", "takeoff": "взлётная", "landing": "посадочная"}


def skin_friction(re: float, mach: float) -> float:
    """Турбулентный коэффициент трения (Шлихтинг) со сжимаемостью."""
    re = max(re, 1e4)
    return 0.455 / (math.log10(re) ** 2.58 * (1 + 0.144 * mach**2) ** 0.65)


class Aerodynamics:
    def __init__(self, ac: Aircraft, n_span: int = 40, n_chord: int = 4):
        self.ac = ac
        w = ac.wing
        self.pf = Planform.from_wing(w)
        self.S = w.area
        self.AR = self.pf.AR
        self.sweep_c4 = math.radians(w.sweep_c4_deg)
        self.sweep_le = self.pf.sweep(0.0)
        self.sweep_c2 = self.pf.sweep(0.5)
        self.sweep_tmax = self.pf.sweep(0.3)
        self.e = self._oswald()
        self.K = 1 / (math.pi * self.AR * self.e)
        # VLM: чистое крыло, углы — относительно оси фюзеляжа
        self.vlm = VLM(self.pf, w.airfoil, n_span, n_chord, w.incidence_deg)
        self.vlm_cla, a0, r0, _ = self.vlm.lift_slope()
        self.alpha0 = {"clean": a0}
        for cfg in ("takeoff", "landing"):
            hl = getattr(w, cfg)
            # прирост α0 по эффективной доле механизации ~ dα0 (задаётся пользователем)
            self.alpha0[cfg] = a0 + math.radians(hl.dalpha0_deg)
        self.vlm_e = self.vlm.solve(5.0).e
        self.airfoil_alpha0 = zero_lift_angle(w.airfoil)

    # ------------------------------------------------------------------ геометрия
    def _oswald(self) -> float:
        A = self.AR
        e_straight = 1.78 * (1 - 0.045 * A**0.68) - 0.64
        e_swept = 4.61 * (1 - 0.045 * A**0.68) * math.cos(self.sweep_le) ** 0.15 - 3.1
        s = math.degrees(self.sweep_le)
        if s <= 0:
            e = e_straight
        elif s >= 30:
            e = e_swept
        else:
            e = e_straight + (e_swept - e_straight) * s / 30
        return float(min(max(e, 0.55), 0.92))

    def wetted_areas(self) -> dict:
        ac = self.ac
        tc = ac.wing.thickness_ratio
        f = ac.fuselage
        fr = f.length / f.diameter
        sw_fus = math.pi * f.diameter * f.length * (1 - 2 / fr) ** (2 / 3) * (1 + 1 / fr**2)
        res = {
            "wing": ac.wing.area * ac.wing.exposed_fraction * (1.977 + 0.52 * tc),
            "htail": ac.htail.area * (1.977 + 0.52 * ac.htail.thickness_ratio),
            "vtail": ac.vtail.area * (1.977 + 0.52 * ac.vtail.thickness_ratio),
            "fuselage": sw_fus,
        }
        n = ac.nacelles
        if n.count > 0 and n.length > 0:
            res["nacelles"] = n.count * math.pi * n.diameter * n.length * 0.9
        return res

    # ------------------------------------------------------------------ сопротивление
    def cd0_breakdown(self, mach: float, h: float) -> dict:
        ac = self.ac
        at = isa(h)
        V = max(mach, 0.05) * at.a
        rn = at.rho * V / at.mu
        swet = self.wetted_areas()
        M = max(mach, 0.05)

        def surf(tc, sweep_m, lref, q=1.0):
            ff = (1 + 0.6 / 0.3 * tc + 100 * tc**4) * (1.34 * M**0.18 * math.cos(sweep_m) ** 0.28)
            return skin_friction(rn * lref, mach) * max(ff, 1.0) * q

        f = ac.fuselage
        fr = f.length / f.diameter
        ht, vt = ac.htail, ac.vtail
        comp = {
            "wing": surf(ac.wing.thickness_ratio, self.sweep_tmax, self.pf.mac) * swet["wing"],
            "htail": surf(ht.thickness_ratio, math.radians(ht.sweep_c4_deg),
                          math.sqrt(ht.area / ht.aspect_ratio), 1.05) * swet["htail"],
            "vtail": surf(vt.thickness_ratio, math.radians(vt.sweep_c4_deg),
                          math.sqrt(vt.area / vt.aspect_ratio), 1.05) * swet["vtail"],
            "fuselage": skin_friction(rn * f.length, mach) * (1 + 60 / fr**3 + fr / 400)
            * swet["fuselage"],
        }
        n = ac.nacelles
        if "nacelles" in swet:
            fn = n.length / n.diameter
            comp["nacelles"] = skin_friction(rn * n.length, mach) * (1 + 0.35 / fn) * 1.3 \
                * swet["nacelles"]
        cd = {k: v / self.S for k, v in comp.items()}
        base = sum(cd.values())
        cd["misc"] = base * ac.operations.misc_drag_fraction
        cd["total"] = base + cd["misc"]
        return cd

    @lru_cache(maxsize=4096)
    def _cd0_cached(self, m_r: float, h_r: float) -> float:
        return self.cd0_breakdown(m_r, h_r)["total"]

    def cd0(self, mach: float, h: float, config: str = "clean") -> float:
        v = self._cd0_cached(round(mach, 2), round(h / 250) * 250.0)
        if config != "clean":
            v += getattr(self.ac.wing, config).dCD0
        return v

    def mach_dd(self, CL: float) -> float:
        """Число Маха кризиса сопротивления (уравнение Корна)."""
        c = math.cos(self.sweep_c4)
        w = self.ac.wing
        return w.korn_factor / c - w.thickness_ratio / c**2 - CL / (10 * c**3)

    def cd_wave(self, CL: float, mach: float) -> float:
        mcr = self.mach_dd(CL) - (0.1 / 80) ** (1 / 3)
        return 20 * (mach - mcr) ** 4 if mach > mcr else 0.0

    def k_factor(self, config: str = "clean", ground_h: float | None = None) -> float:
        K = self.K
        if config == "landing":
            K *= 1.05
        if ground_h is not None:
            r = (16 * ground_h / self.ac.wing.span) ** 2
            K *= r / (1 + r)
        return K

    def cd(self, CL, mach: float, h: float, config: str = "clean"):
        cd = self.cd0(mach, h, config) + self.k_factor(config) * np.asarray(CL) ** 2
        if mach > 0.4:
            cd = cd + np.vectorize(lambda c: self.cd_wave(c, mach))(CL)
        return cd

    # ------------------------------------------------------------------ подъёмная сила
    def cl_alpha(self, mach: float = 0.2) -> float:
        """CLα самолёта (крыло+фюзеляж) по DATCOM/Raymer, 1/рад."""
        A = self.AR
        b2 = max(1 - mach**2, 0.05)
        eta = 0.95
        base = 2 * math.pi * A / (2 + math.sqrt(4 + A**2 * b2 / eta**2
                                                * (1 + math.tan(self.sweep_c2) ** 2 / b2)))
        F = min(1.07 * (1 + self.ac.fuselage.diameter / self.ac.wing.span) ** 2, 1.2)
        return base * self.ac.wing.exposed_fraction * F

    def clmax(self, config: str = "clean") -> float:
        w = self.ac.wing
        base = 0.9 * w.airfoil_clmax * math.cos(self.sweep_c4)
        if config != "clean":
            base += getattr(w, config).dCLmax
        return base

    def alpha_stall(self, config: str = "clean", mach: float = 0.2) -> float:
        """Угол сваливания (рад) с поправкой на нелинейность ΔαCLmax ≈ 2°."""
        return self.alpha0[config] + self.clmax(config) / self.cl_alpha(mach) + math.radians(2.0)

    def lift_curve(self, config: str = "clean", alphas_deg=None, mach: float = 0.2):
        """CL(α) включая закритическую область (модель для отображения режимов срыва)."""
        if alphas_deg is None:
            alphas_deg = np.linspace(-6, 30, 145)
        a = np.radians(np.asarray(alphas_deg, float))
        cla = self.cl_alpha(mach)
        a0 = self.alpha0[config]
        clm = self.clmax(config)
        a_s = self.alpha_stall(config, mach)
        lin = cla * (a - a0)
        # парабола, касательная к линейному участку в a_k и с вершиной (a_s, CLmax):
        # при ΔαCLmax = 2° точка касания лежит на 4° ниже α сваливания
        d = 2 * (a_s - a0 - clm / cla)
        a_k = a_s - d
        quad = clm - cla / (2 * d) * (a_s - a) ** 2
        pre = np.where(a < a_k, lin, quad)
        cl_fp = 1.1 * np.sin(2 * a)                    # «пластина» после срыва
        post = cl_fp + (clm - cl_fp) * np.exp(-(a - a_s) / math.radians(3.0))
        cl = np.where(a <= a_s, pre, np.minimum(post, clm))
        return np.degrees(a), cl

    # ------------------------------------------------------------------ сводки
    def polar(self, mach: float, h: float, config="clean", cl=None):
        if cl is None:
            cl = np.linspace(-0.2, self.clmax(config), 60)
        cd = self.cd(cl, mach, h, config)
        return np.asarray(cl), np.asarray(cd)

    def ld_max(self, mach: float, h: float, config="clean"):
        cl, cd = self.polar(mach, h, config, np.linspace(0.05, self.clmax(config), 400))
        i = int(np.argmax(cl / cd))
        return float(cl[i] / cd[i]), float(cl[i])

    def summary(self, mach: float, h: float) -> dict:
        ld, cl_opt = self.ld_max(mach, h)
        bd = self.cd0_breakdown(mach, h)
        return {
            "aspect_ratio": self.AR, "mac": self.pf.mac, "root_chord": self.pf.cr,
            "tip_chord": self.pf.ct, "x_ac_wing": self.pf.x_ac,
            "sweep_le_deg": math.degrees(self.sweep_le),
            "oswald_e": self.e, "K": self.K, "vlm_span_efficiency": self.vlm_e,
            "cl_alpha_aircraft_per_rad": self.cl_alpha(mach),
            "cl_alpha_vlm_wing_per_rad": self.vlm_cla,
            "alpha0_deg": {k: math.degrees(v) for k, v in self.alpha0.items()},
            "airfoil_alpha0_deg": math.degrees(self.airfoil_alpha0),
            "clmax": {c: self.clmax(c) for c in CONFIGS},
            "alpha_stall_deg": {c: math.degrees(self.alpha_stall(c)) for c in CONFIGS},
            "cd0_cruise": bd["total"], "cd0_breakdown": bd,
            "wetted_areas": self.wetted_areas(),
            "ld_max": ld, "cl_ld_max": cl_opt,
            "mach_dd_at_cl_0.4": self.mach_dd(0.4),
        }
