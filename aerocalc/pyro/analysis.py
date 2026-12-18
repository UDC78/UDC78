"""Комплексный расчёт пиротехнического старта."""
from __future__ import annotations

import copy
import datetime as dt
import math
import time

import numpy as np

from .. import __version__
from ..units import G0, KT
from .motor import motor_curve
from .checks import case_strength, jet_zone, plume, propeller, rail_strength, separation
from .engine import EngineModel
from .sim import Simulator, air_density, case_trajectory


def _curve_json(c: dict) -> dict:
    out = {k: v for k, v in c.items() if k not in ("t", "F", "p", "burned_fraction")}
    out["t"] = c["t"].tolist()
    out["F"] = c["F"].tolist()
    if c.get("p") is not None:
        out["p_MPa"] = (np.asarray(c["p"]) / 1e6).tolist()
    return out


def _quick(cfg, curve, **kw):
    T = kw.pop("T", None)
    return Simulator(cfg, curve, **kw).run(dt=0.008, T=T, history=False)


def _wilson_low(k: int, n: int, z: float = 1.645) -> float:
    """Нижняя граница вероятности успеха (односторонняя, 95 %)."""
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d


def design_chart(cfg, curve, n: int = 13) -> dict:
    """Проектная диаграмма: масштаб тяги × масштаб времени работы (импульс = kF·kt·I0)."""
    kf = np.linspace(0.4, 2.2, n)
    kt = np.linspace(0.4, 2.2, n)
    V = np.zeros((n, n))
    NX = np.zeros((n, n))
    OK = np.zeros((n, n), bool)
    tb = curve["burn_time_s"]
    for i, f in enumerate(kf):
        for j, t in enumerate(kt):
            r = _quick(cfg, curve, thrust_scale=float(f), time_scale=float(t), T=tb * t + 2.5)
            V[i, j] = r["burnout"]["V_over_VS"]
            NX[i, j] = r["n_x_max"]
            OK[i, j] = r["ok"]
    return {"thrust_scale": kf.tolist(), "time_scale": kt.tolist(), "V_over_VS": V.tolist(), "n_x_max": NX.tolist(),
            "ok": OK.tolist(), "F_mean_N": curve["F_mean_N"] * cfg.motor.count, "burn_s": tb,
            "required_V_over_VS": cfg.requirements.min_speed_factor, "n_x_allow": cfg.requirements.n_x_max}


def required_thrust(cfg, curve, hot_curve=None) -> dict:
    """Минимальный множитель тяги (при том же времени работы), обеспечивающий все критерии
    (по холодному заряду), и максимальный — по перегрузке и прочим критериям (по горячему заряду)."""
    def ok(c, k):
        return _quick(cfg, c, thrust_scale=k)["ok"]
    hi = next((k for k in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0) if ok(curve, k)), None)
    if hi is None:
        return {"found": False}
    lo = 0.05
    if ok(curve, lo):
        hi = lo
    else:
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if ok(curve, mid) else (mid, hi)
    F = curve["F_mean_N"] * cfg.motor.count
    out = {"found": True, "scale": hi, "F_mean_required_N": hi * F,
           "impulse_required_Ns": hi * curve["impulse_Ns"] * cfg.motor.count, "margin_pct": 100 * (1 / hi - 1)}
    hc = hot_curve or curve
    if ok(hc, 1.0):
        lo2, hi2 = 1.0, 6.0
        if not ok(hc, hi2):
            for _ in range(14):
                mid = 0.5 * (lo2 + hi2)
                lo2, hi2 = (mid, hi2) if ok(hc, mid) else (lo2, mid)
        out.update({"max_scale_hot": lo2, "F_mean_max_N": lo2 * hc["F_mean_N"] * cfg.motor.count,
                    "upper_margin_pct": 100 * (lo2 - 1)})
    return out


def _with(cfg, path: str, value):
    c = copy.deepcopy(cfg)
    obj = c
    parts = path.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], value)
    return c


def _bisect_limit(ok, lo: float, hi: float, n: int = 10) -> float:
    """Наибольшее x из [lo, hi], при котором ok(x) (ok(lo) предполагается истинным)."""
    if ok(hi):
        return hi
    if not ok(lo):
        return lo
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def runs_needed(k: int, n: int, p_req: float) -> int | None:
    """Число испытаний, при котором та же доля отказов подтвердит P ≥ p_req (нижняя граница 95 %)."""
    if n == 0:
        return None
    q = 1 - k / n
    if k / n < p_req:
        return None
    for m in range(n, 200001, max(1, n // 20)):
        if _wilson_low(round(m * (1 - q)), m) >= p_req:
            return m
    return None


def monte_carlo(cfg, base_T: float, limits: dict | None = None) -> dict:
    """Статистические испытания; ветер ограничен эксплуатационными ограничениями пуска (limits)."""
    lim = limits or {}
    ds = cfg.dispersion
    rng = np.random.default_rng(ds.seed)
    rows = []
    cache = {}
    for _ in range(max(ds.runs, 0)):
        T = float(np.clip(rng.normal(base_T, ds.temperature_C), -60, 70)) if ds.temperature_C > 0 else base_T
        Tk = round(T)
        if Tk not in cache:
            cache[Tk] = motor_curve(cfg.motor, Tk, cfg.environment.altitude_m)
        ov = {"misalignment_deg": cfg.motor.misalignment_deg + rng.normal(0, ds.misalignment_deg),
              "offset_m": cfg.motor.offset_m + rng.normal(0, ds.offset_m),
              "mass_factor": 1 + rng.normal(0, ds.mass_pct / 100),
              "cma_factor": 1 + rng.normal(0, ds.Cm_alpha_pct / 100),
              "headwind_ms": float(np.clip(cfg.environment.headwind_ms + rng.normal(0, ds.headwind_ms),
                                           lim.get("tailwind_max_ms", -99) * -1, lim.get("headwind_max_ms", 99))),
              "crosswind_ms": float(np.clip(cfg.environment.crosswind_ms + rng.normal(0, ds.crosswind_ms),
                                            -lim.get("crosswind_max_ms", 99), lim.get("crosswind_max_ms", 99))),
              "misalignment_lat_deg": cfg.motor.misalignment_lat_deg + rng.normal(0, ds.misalignment_deg),
              "imbalance": rng.normal(0, ds.imbalance_pct / 100) if cfg.motor.count >= 2 else 0.0}
        kf = 1 + rng.normal(0, ds.thrust_pct / 100)
        kt = 1 + rng.normal(0, ds.burn_time_pct / 100)
        T_end = min(cfg.sim_time_s, cache[Tk]["burn_time_s"] * kt + 4.0)
        r = Simulator(cfg, cache[Tk], thrust_scale=kf, time_scale=kt, overrides=ov).run(dt=0.008, T=T_end,
                                                                                         history=False)
        ct = case_trajectory(cfg, r["case_release"], dt=0.02)
        rows.append({"T_C": T, "thrust_scale": kf, "time_scale": kt, **{k: float(v) for k, v in ov.items()},
                     "ok": r["ok"], "crashed": r["crashed"], "V_burnout_over_VS": r["burnout"]["V_over_VS"],
                     "n_x_max": r["n_x_max"], "alpha_max_deg": r["alpha_max_deg"], "min_height_m": r["min_height_m"],
                     "theta_dev_deg": r["theta_dev_deg"], "bank_max_deg": r["lateral"]["bank_max_deg"],
                     "sideslip_max_deg": r["lateral"]["sideslip_max_deg"],
                     "failed": [c["name"] for c in r["checks"] if not c["ok"]],
                     "case_impact_x_m": ct["impact_x_m"] if ct else None})
    n = len(rows)
    k = sum(r["ok"] for r in rows)
    fails: dict = {}
    for r in rows:
        for f in r["failed"]:
            fails[f] = fails.get(f, 0) + 1

    def stats(key):
        v = np.array([r[key] for r in rows if r[key] is not None], float)
        if not len(v):
            return None
        return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
                "p01": float(np.percentile(v, 1)), "p99": float(np.percentile(v, 99))}
    return {"runs": n, "success": k, "probability": k / n if n else 0.0, "probability_low95": _wilson_low(k, n),
            "failure_modes": fails,
            "stats": {key: stats(key) for key in ("V_burnout_over_VS", "n_x_max", "alpha_max_deg", "min_height_m",
                                                  "theta_dev_deg", "bank_max_deg", "sideslip_max_deg",
                                                  "case_impact_x_m")},
            "rows": rows}


def run_pyro(cfg, quick: bool = False) -> dict:
    t0 = time.time()
    warnings = cfg.validate()
    env = cfg.environment
    T0 = env.temperature_C
    nom_curve = motor_curve(cfg.motor, T0, env.altitude_m)
    warnings += nom_curve["notes"]
    res = {"meta": {"program": "AeroCalc / пиростарт", "version": __version__, "name": cfg.name,
                    "description": cfg.description, "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                    **cfg.meta},
           "input": cfg.to_dict(), "warnings": warnings}
    nom = Simulator(cfg, nom_curve).run()
    eng = EngineModel(cfg, air_density(env), env.altitude_m, cfg.aircraft.engine_on)
    res["engine"] = eng.summary()
    if eng.piston:
        from ..atmosphere import isa
        a_snd = math.sqrt(1.4 * 287.05 * (isa(env.altitude_m).T if env.air_temperature_C is None
                                          else env.air_temperature_C + 273.15))
        v_end = nom["end"]["V_kt"] * KT
        m_tip = math.hypot(eng.omega * cfg.engine.prop_diameter_m / 2, v_end) / a_snd
        res["engine"]["tip_mach"] = m_tip
        if m_tip > 0.85:
            warnings.append(f"Число Маха конца лопасти винта {m_tip:.2f} > 0.85 — волновые потери и шум; "
                            "уменьшите обороты или диаметр винта")
    res["motor"] = {"nominal": _curve_json(nom_curve), "count": cfg.motor.count,
                    "total_impulse_Ns": nom_curve["impulse_Ns"] * cfg.motor.count,
                    "total_propellant_kg": nom_curve["propellant_kg"] * cfg.motor.count}
    res["nominal"] = nom
    res["case"] = case_trajectory(cfg, nom["case_release"])
    a_case = nom["n_x_max"] * G0
    res["loads"] = {
        "shoe_front_N": nom["shoe_load_max_N"]["front"], "shoe_rear_N": nom["shoe_load_max_N"]["rear"],
        "booster_mount_N": nom_curve["F_max_N"] * (1 - cfg.motor.case_mass_kg / max(nom["launch_mass_kg"], 1e-6)),
        "booster_thrust_max_N": nom_curve["F_max_N"],
        "case_inertial_N": cfg.motor.case_mass_kg * a_case,
        "equipment_n_x_max": nom["n_x_max"],
        "equipment_load_per_kg_N": nom["n_x_max"] * G0,
    }
    # температура заряда
    temps = []
    curves = {}
    for T in sorted(set(cfg.temperatures_C + [T0])):
        c = motor_curve(cfg.motor, T, env.altitude_m)
        curves[T] = c
        r = Simulator(cfg, c).run(dt=0.006)
        temps.append({"T_C": T, "F_mean_N": c["F_mean_N"] * cfg.motor.count, "F_max_N": c["F_max_N"] * cfg.motor.count,
                      "burn_s": c["burn_time_s"], "impulse_Ns": c["impulse_Ns"] * cfg.motor.count,
                      "pc_max_MPa": c.get("pc_max_MPa"), "ok": r["ok"], "V_exit_kt": r["exit"]["V_kt"],
                      "V_burnout_kt": r["burnout"]["V_kt"], "V_burnout_over_VS": r["burnout"]["V_over_VS"],
                      "n_x_max": r["n_x_max"], "alpha_max_deg": r["alpha_max_deg"], "min_height_m": r["min_height_m"],
                      "failed": [x["name"] for x in r["checks"] if not x["ok"]], "notes": c["notes"],
                      "history": {k: r["history"][k] for k in ("t", "x", "V", "z", "nx", "Tb", "theta", "phase")}})
        for n_ in c["notes"]:
            if n_ not in warnings:
                warnings.append(f"T = {T:.0f} °C: {n_}")
    res["temperatures"] = temps
    res["motor"]["curves"] = {str(T): {"t": c["t"].tolist(), "F": (c["F"] * cfg.motor.count).tolist(),
                                       "p_MPa": None if c.get("p") is None else (np.asarray(c["p"]) / 1e6).tolist()}
                              for T, c in curves.items()}
    # ветер
    wind = []
    for w in (-5.0, 0.0, 5.0, 10.0, 15.0):
        c2 = _with(cfg, "environment.headwind_ms", w)
        r = Simulator(c2, nom_curve).run(dt=0.006, history=False)
        ct = case_trajectory(c2, r["case_release"])
        wind.append({"headwind_ms": w, "ok": r["ok"], "V_exit_air_kt": r["exit"]["V_kt"] + w / KT,
                     "V_burnout_over_VS": r["burnout"]["V_over_VS"], "alpha_max_deg": r["alpha_max_deg"],
                     "min_height_m": r["min_height_m"], "case_impact_x_m": ct["impact_x_m"] if ct else None})
    res["wind"] = wind
    h_allow = _bisect_limit(lambda w: _quick(cfg, nom_curve, overrides={"headwind_ms": w})["ok"], 0.0, 25.0)
    t_allow = _bisect_limit(lambda w: _quick(cfg, nom_curve, overrides={"headwind_ms": -w})["ok"], 0.0, 15.0)
    # пусковая установка
    rail = []
    for L in sorted({0.0, 1.0, 2.0, 3.0, 4.0, 6.0, cfg.launcher.rail_length_m}):
        r = _quick(_with(cfg, "launcher.rail_length_m", L), nom_curve)
        rail.append({"rail_length_m": L, "V_exit_kt": r["exit"]["V_kt"], "tipoff_deg_s": r["exit"]["pitch_rate_deg_s"],
                     "min_height_m": r["min_height_m"], "alpha_max_deg": r["alpha_max_deg"], "ok": r["ok"]})
    angle = []
    for g in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        r = _quick(_with(cfg, "launcher.angle_deg", g), nom_curve)
        angle.append({"angle_deg": g, "min_height_m": r["min_height_m"], "V_burnout_over_VS": r["burnout"]["V_over_VS"],
                      "alpha_max_deg": r["alpha_max_deg"], "theta_dev_deg": r["theta_dev_deg"], "ok": r["ok"]})
    res["launcher_study"] = {"rail": rail, "angle": angle}
    # линия тяги
    off = []
    for e in np.linspace(-0.04, 0.04, 9):
        ra = _quick(cfg, nom_curve, overrides={"offset_m": float(e)})
        rn = _quick(_with(cfg, "control.autopilot", False), nom_curve, overrides={"offset_m": float(e)})
        off.append({"offset_m": float(e), "theta_dev_ap_deg": ra["theta_dev_deg"], "alpha_max_ap_deg": ra["alpha_max_deg"],
                    "ok_ap": ra["ok"], "theta_dev_free_deg": rn["theta_dev_deg"], "alpha_max_free_deg": rn["alpha_max_deg"],
                    "ok_free": rn["ok"]})
    mis = []
    for m in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        r = _quick(cfg, nom_curve, overrides={"misalignment_deg": m})
        mis.append({"misalignment_deg": m, "theta_dev_deg": r["theta_dev_deg"], "alpha_max_deg": r["alpha_max_deg"],
                    "ok": r["ok"]})
    ok_off = [x["offset_m"] for x in off if x["ok_ap"]]
    ok_mis = [x["misalignment_deg"] for x in mis if x["ok"]]
    res["thrust_line"] = {"offset": off, "misalignment": mis,
                          "offset_allowed_m": [min(ok_off), max(ok_off)] if ok_off else None,
                          "misalignment_allowed_deg": [min(ok_mis), max(ok_mis)] if ok_mis else None}
    # боковой ветер
    cross = []
    for w in sorted({0.0, 3.0, 5.0, 7.0, 10.0, 15.0, cfg.requirements.design_crosswind_ms}):
        r = Simulator(cfg, nom_curve, overrides={"crosswind_ms": w}).run(dt=0.006, history=w == cfg.requirements.design_crosswind_ms)
        row = {"crosswind_ms": w, "ok": r["ok"], **r["lateral"], "rail_lateral_N": r["shoe_load_max_N"]["lateral"],
               "failed": [x["name"] for x in r["checks"] if not x["ok"]]}
        if "history" in r:
            row["history"] = {k: r["history"][k] for k in ("t", "phi", "beta", "psi", "y", "da", "dr")}
        cross.append(row)
    w_allow = _bisect_limit(lambda w: _quick(cfg, nom_curve, overrides={"crosswind_ms": w})["ok"], 0.0, 25.0)
    res["crosswind"] = {"cases": cross, "allowed_ms": w_allow, "design_ms": cfg.requirements.design_crosswind_ms,
                        "ok": w_allow >= cfg.requirements.design_crosswind_ms}
    # отказные и нерасчётные случаи (справочно)
    fail_cases = []

    def _case(name, c_=cfg, curve=nom_curve, **ov):
        r = Simulator(c_, curve, overrides=ov).run(dt=0.006, history=False)
        fail_cases.append({"case": name, "ok": r["ok"], "crashed": r["crashed"],
                           "V_burnout_over_VS": r["burnout"]["V_over_VS"], "min_height_m": r["min_height_m"],
                           "alpha_max_deg": r["alpha_max_deg"], "bank_max_deg": r["lateral"]["bank_max_deg"],
                           "heading_max_deg": r["lateral"]["heading_max_deg"],
                           "failed": [x["name"] for x in r["checks"] if not x["ok"]]})
    n_b = cfg.motor.count
    if n_b >= 2:
        _case("Отказ одного ускорителя", scales=[0.0] + [1.0] * (n_b - 1))
        _case("Задержка воспламенения одного ускорителя 0.1 с", delays=[0.0] * (n_b - 1) + [0.1])
        _case("Разнотяг ускорителей 10 %", imbalance=0.10)
    else:
        r_ = Simulator(cfg, nom_curve, thrust_scale=0.85).run(dt=0.006, history=False)
        fail_cases.append({"case": "Недобор тяги ускорителя 15 %", "ok": r_["ok"], "crashed": r_["crashed"],
                           "V_burnout_over_VS": r_["burnout"]["V_over_VS"], "min_height_m": r_["min_height_m"],
                           "alpha_max_deg": r_["alpha_max_deg"], "bank_max_deg": r_["lateral"]["bank_max_deg"],
                           "heading_max_deg": r_["lateral"]["heading_max_deg"],
                           "failed": [x["name"] for x in r_["checks"] if not x["ok"]]})
    if cfg.aircraft.engine_on:
        _case("Отказ маршевого двигателя на старте", engine_on=False)
    _case("Боковой перекос тяги 1°", misalignment_lat_deg=cfg.motor.misalignment_lat_deg + 1.0)
    _case("Включение автопилота с задержкой 0.3 с",
          c_=_with(cfg, "control.engage_delay_s", cfg.control.engage_delay_s + 0.3))
    _case("Отказ автопилота", c_=_with(cfg, "control.autopilot", False))
    res["failures"] = fail_cases
    # условия площадки (высота и температура воздуха; заряд — при температуре воздуха)
    sites = []
    for alt, Ta in cfg.sites:
        c2 = _with(_with(cfg, "environment.altitude_m", float(alt)), "environment.air_temperature_C", float(Ta))
        cu = motor_curve(cfg.motor, float(Ta), float(alt))
        r = Simulator(c2, cu).run(dt=0.006, history=False)
        e2 = EngineModel(c2, r["air_density"], float(alt), cfg.aircraft.engine_on)
        sites.append({"altitude_m": alt, "air_T_C": Ta, "rho": r["air_density"], "VS_kt": r["VS_kt"],
                      "engine_T_static_N": e2.T_static, "engine_power_kW": e2.P / 1000 if e2.piston else None,
                      "engine_curve": e2.summary()["thrust_curve"],
                      "V_burnout_over_VS": r["burnout"]["V_over_VS"], "n_x_max": r["n_x_max"],
                      "min_height_m": r["min_height_m"], "alpha_max_deg": r["alpha_max_deg"], "ok": r["ok"],
                      "failed": [x["name"] for x in r["checks"] if not x["ok"]]})
    res["sites"] = sites
    # потребная тяга: на холодном заряде (минимальная тяга)
    T_cold = min(curves)
    T_hot = max(curves)
    res["required"] = {"cold_T_C": T_cold, "hot_T_C": T_hot, **required_thrust(cfg, curves[T_cold], curves[T_hot])}
    # инженерные проверки
    hot = curves[T_hot]
    res["checks"] = {"case_strength": case_strength(cfg, curves, cfg.dispersion.thrust_pct),
                     "plume": plume(cfg, nom_curve), "jet_zone": jet_zone(cfg, hot),
                     "separation": separation(cfg, nom), "rail": rail_strength(cfg, nom),
                     "propeller": propeller(cfg, [{"label": f"номинал {T0:.0f} °C", "history": nom["history"]}]
                                            + [{"label": f"заряд {x['T_C']:.0f} °C", "history": x["history"]}
                                               for x in temps])}
    res["design_chart"] = design_chart(cfg, nom_curve, 9 if quick else 13)
    # статистика
    if quick:
        cfg = _with(cfg, "dispersion.runs", min(cfg.dispersion.runs, 40))
    # эксплуатационные ограничения по ветру: с запасом 10 % от предельных значений, боковой — не более расчётного
    limits = {"headwind_max_ms": math.floor(0.9 * h_allow * 2) / 2, "tailwind_max_ms": math.floor(0.9 * t_allow * 2) / 2,
              "crosswind_max_ms": min(cfg.requirements.design_crosswind_ms, math.floor(0.9 * w_allow * 2) / 2),
              "headwind_allowed_ms": h_allow, "tailwind_allowed_ms": t_allow, "crosswind_allowed_ms": w_allow}
    res["wind_limits"] = limits
    res["monte_carlo"] = monte_carlo(cfg, T0, limits)
    mc = res["monte_carlo"]
    impacts = [r["case_impact_x_m"] for r in mc["rows"] if r["case_impact_x_m"] is not None]
    nom_imp = res["case"]["impact_x_m"] if res["case"] else None
    if impacts or nom_imp is not None:
        allx = impacts + [nom_imp] + [w["case_impact_x_m"] for w in wind if w["case_impact_x_m"] is not None]
        res["safety_zone"] = {"case_impact_min_m": float(min(allx)), "case_impact_max_m": float(max(allx)),
                              "recommended_zone_m": float(1.2 * max(allx) + 50.0),
                              "note": "дальность падения корпуса по номинальному старту, ветру −5…+15 м/с и "
                                      "статистическим испытаниям; зона = 1.2·max + 50 м"}
    # заключение
    concl = []
    concl.append(("Номинальный старт (T = %.0f °C)" % T0, nom["ok"]))
    for x in temps:
        concl.append((f"Температура заряда {x['T_C']:.0f} °C", x["ok"]))
    req = cfg.requirements
    p_req = req.min_success_probability
    n_need = math.ceil(math.log(0.05) / math.log(p_req)) if 0 < p_req < 1 else 0
    mc["runs_needed_zero_failures"] = n_need
    txt = f"Вероятность успешного старта ≥ {p_req:.2f} (нижняя граница, доверие 95 %)"
    if not mc["runs"]:
        concl.append((txt + " — статистические испытания не проводились", None))
    elif mc["probability_low95"] >= p_req:
        concl.append((txt, True))
    elif mc["probability"] >= p_req:
        k_f = mc["runs"] - mc["success"]
        need = n_need if k_f == 0 else runs_needed(mc["success"], mc["runs"], p_req)
        mc["runs_needed"] = need
        tail = (f"без отказов нужно ≥ {need}" if k_f == 0 else
                f"при той же доле отказов ({k_f} из {mc['runs']}) нужно ≈ {need}" if need else
                "устраните причины отказов")
        concl.append((txt + f" — не подтверждено: мало испытаний ({tail})", None))
    else:
        concl.append((txt, False))
    concl.append((f"Боковой ветер {cfg.requirements.design_crosswind_ms:.0f} м/с "
                  f"(допустимый {res['crosswind']['allowed_ms']:.1f} м/с)", res["crosswind"]["ok"]))
    for x in sites:
        concl.append((f"Площадка H = {x['altitude_m']:.0f} м, t = {x['air_T_C']:.0f} °C", x["ok"]))
    ck = res["checks"]
    if ck["case_strength"]:
        concl.append((f"Прочность корпуса двигателя (η = {ck['case_strength']['safety_factor']:.2f})",
                      ck["case_strength"]["ok"]))
    if ck["plume"]["applicable"]:
        concl.append((f"Струя ускорителя не задевает оперение (зазор {ck['plume']['clearance_m']:.2f} м)",
                      ck["plume"]["ok"]))
    if ck["separation"]:
        concl.append((f"Сброшенный корпус проходит мимо оперения (зазор {ck['separation']['min_clearance_m']:.2f} м)",
                      ck["separation"]["ok"]))
    pp = ck["propeller"]
    if pp:
        rc = pp["rail_clearance_m"]
        concl.append((f"Винт не касается направляющей и земли (зазор "
                      f"{'—' if rc is None else f'{rc:.2f}'} / {pp['ground_clearance_m']:.2f} м)", pp["ok"]))
        if ck["plume"].get("prop", {}).get("applicable"):
            concl.append((f"Струя ускорителя не попадает в винт (зазор {ck['plume']['prop']['clearance_m']:.2f} м)",
                          ck["plume"]["prop"]["ok"]))
        if ck["separation"] and ck["separation"].get("prop"):
            concl.append((f"Сброшенный корпус проходит мимо винта (зазор "
                          f"{ck['separation']['prop']['min_clearance_m']:.2f} м)", ck["separation"]["prop"]["ok"]))
    if ck["rail"]:
        concl.append((f"Прочность и жёсткость направляющей (σ = {ck['rail']['stress_MPa']:.0f} МПа)", ck["rail"]["ok"]))
    if res["required"]["found"]:
        concl.append(("Запас по тяге на холодном заряде ≥ 0", res["required"]["margin_pct"] >= 0))
    else:
        concl.append(("Подходящая тяга ускорителя на холодном заряде найдена", False))
    concl = [(a, None if b is None else bool(b)) for a, b in concl]
    res["conclusion"] = [{"item": a, "ok": b} for a, b in concl]
    res["ok"] = all(b is True for _, b in concl)
    res["status"] = ("ok" if res["ok"] else
                     "fail" if any(b is False for _, b in concl) else "unconfirmed")
    res["summary"] = _summary(res)
    res["meta"]["runtime_s"] = time.time() - t0
    from ..analysis import jsonable
    return jsonable(res)


def _engine_txt(e: dict) -> str:
    if e["type"] == "piston":
        pl = "толкающий" if e["placement"] == "pusher" else "тянущий"
        return f"ДВС {e['power_kW']:.0f} кВт, {pl} винт, тяга на месте {e['T_static_N']:.0f} Н"
    return f"тяга на месте {e['T_static_N']:.0f} Н" if e["T_static_N"] > 0 else "выключен"


def _summary(r) -> dict:
    n = r["nominal"]
    s = {"Итог": {"ok": "СТАРТ ОБЕСПЕЧЕН", "fail": "ТРЕБУЕТСЯ ДОРАБОТКА",
                  "unconfirmed": "ОБЕСПЕЧЕН, НЕ ПОДТВЕРЖДЁН СТАТИСТИКОЙ"}[r["status"]],
         "Стартовая масса, кг": n["launch_mass_kg"],
         "Маршевый двигатель": _engine_txt(r["engine"]),
         "Суммарный импульс, Н·с": r["motor"]["total_impulse_Ns"],
         "Масса топлива, кг": r["motor"]["total_propellant_kg"],
         "Скорость схода, kt (V/VS)": f"{n['exit']['V_kt']:.1f} ({n['exit']['V_over_VS']:.2f})",
         "Скорость к выгоранию, kt (V/VS)": f"{n['burnout']['V_kt']:.1f} ({n['burnout']['V_over_VS']:.2f})",
         "nx max": n["n_x_max"], "α max, °": n["alpha_max_deg"],
         "Мин. высота после схода, м": n["min_height_m"]}
    rq = r["required"]
    if rq.get("found"):
        s[f"Запас по тяге при {rq['cold_T_C']:.0f} °C, %"] = rq["margin_pct"]
        if "upper_margin_pct" in rq:
            s[f"Допустимое увеличение тяги при {rq['hot_T_C']:.0f} °C, %"] = rq["upper_margin_pct"]
    mc = r["monte_carlo"]
    if mc["runs"]:
        s["Вероятность успешного старта (Монте-Карло)"] = f"{mc['probability']:.3f} (≥ {mc['probability_low95']:.3f} с дов. 95 %)"
    if "safety_zone" in r:
        s["Зона падения корпуса ускорителя, м"] = r["safety_zone"]["recommended_zone_m"]
    wl = r["wind_limits"]
    s["Ограничения пуска по ветру (встречный / попутный / боковой), м/с"] = \
        f"{wl['headwind_max_ms']:.1f} / {wl['tailwind_max_ms']:.1f} / {wl['crosswind_max_ms']:.1f}"
    s["Опасная зона струи за ПУ, м"] = r["checks"]["jet_zone"]["length_m"]
    return s
