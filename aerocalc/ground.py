"""Геометрия шасси: углы отрыва и касания хвостом/винтом, опрокидывание назад и вбок,
зазор винта до земли (CS-23.925), распределение нагрузки на опоры (Raymer, Currey)."""
from __future__ import annotations

import math

from .stability import prop_x_from_nose

PROP_CLEAR_REQ = {"tricycle": 0.18, "taildragger": 0.23}    # CS-23.925, м


def ground_analysis(ac, aero) -> dict:
    g = ac.gear
    if g.type == "none":
        return {"type": "none", "note": "шасси нет (старт с ПУ / посадка на парашюте) — проверки не выполняются"}
    pf = aero.pf
    f = ac.fuselage
    c = pf.mac
    x_fwd = pf.x_le_mac + ac.mass.cg_fwd * c
    x_aft = pf.x_le_mac + ac.mass.cg_aft * c
    H = g.axis_height_m if g.axis_height_m > 0 else ac.weights.gear_length_m + f.diameter / 2
    track = g.track_m if g.track_m > 0 else min(0.25 * ac.wing.span, 3 * f.diameter)
    tri = g.type == "tricycle"
    if g.main_x_m > 0:
        x_mg = g.main_x_m
    else:
        x_mg = x_aft + H * math.tan(math.radians(16.0)) if tri else x_fwd - H * math.tan(math.radians(18.0))
    x_aux = (g.nose_x_m or 0.1 * f.length) if tri else (pf.x_ac + ac.htail.arm)   # носовая / хвостовая опора
    # потребные углы тангажа: отрыв (1.1·VS взл.) и касание (1.15·VS пос.)
    a = aero.cl_alpha(0.15)
    iw = math.radians(ac.wing.incidence_deg)

    def body_angle(cfg, k):
        cl = aero.clmax(cfg) / k ** 2
        return math.degrees(aero.alpha0[cfg] + cl / a - iw)
    k_lof = 1.2 if ac.operations.certification == "MIL" else 1.1          # VLOF / VS
    th_lof, th_td = body_angle("takeoff", k_lof), body_angle("landing", 1.15)
    th_req = max(th_lof, th_td)
    out = {"type": g.type, "axis_height_m": H, "main_gear_x_m": x_mg, "aux_gear_x_m": x_aux, "track_m": track,
           "cg_fwd_x_m": x_fwd, "cg_aft_x_m": x_aft, "liftoff_attitude_deg": th_lof,
           "touchdown_attitude_deg": th_td, "checks": []}

    def chk(name, ok, value):
        out["checks"].append({"name": name, "ok": bool(ok), "value": value})

    # касание хвостом
    if f.tail_type == "twin_boom":
        x_tail = pf.x_ac + ac.htail.arm + 0.5 * math.sqrt(ac.htail.area / max(ac.htail.aspect_ratio, 0.5))
        z_tail = H + ac.tail_booms.z_offset_m - ac.tail_booms.diameter_m / 2
    else:
        x_tail = f.length
        z_tail = H - 0.15 * f.diameter
    if tri:
        th_tail = math.degrees(math.atan2(z_tail, x_tail - x_mg))
        out["tail_strike_deg"] = th_tail
        if th_tail >= th_req + 1.0:
            chk("Угол касания хвостом ≥ угла отрыва и посадки + 1°", True, f"{th_tail:.1f}° (нужно ≥ {th_req + 1:.1f}°)")
        else:
            # отрыв на большей скорости: угол тангажа ограничен касанием хвостом
            al = math.radians(th_tail - 1.0) + iw
            cl = a * (al - aero.alpha0["takeoff"])
            k = math.sqrt(aero.clmax("takeoff") / cl) if cl > 0 else float("inf")
            out["vlof_factor_tail_limited"] = k
            chk("Угол отрыва ограничен касанием хвостом: VLOF/VS ≤ 1.3", k <= 1.3,
                f"касание при {th_tail:.1f}°, отрыв при V ≥ {k:.2f}·VS (нужно {th_req + 1:.1f}° при {k_lof:.1f}·VS)")
        tip = math.degrees(math.atan2(x_mg - x_aft, H))
        out["tip_back_deg"] = tip
        chk("Угол опрокидывания на хвост ≥ 15° (задняя центровка)", tip >= 15.0, f"{tip:.1f}°")
        nose_fwd = (x_mg - x_fwd) / (x_mg - x_aux)
        nose_aft = (x_mg - x_aft) / (x_mg - x_aux)
        out["nose_load_fraction"] = [nose_aft, nose_fwd]
        chk("Нагрузка на носовую опору 5…25 % (центровки)", nose_aft >= 0.05 and nose_fwd <= 0.25,
            f"{100 * nose_aft:.0f}…{100 * nose_fwd:.0f} %")
        # опрокидывание вбок (Currey): угол между вертикалью и линией ЦМ — линия носовая–основная опора
        ang = math.atan2(track / 2, x_mg - x_aux)
        dmin = (x_fwd - x_aux) * math.sin(ang)
        psi = math.degrees(math.atan2(H, dmin))
        out["overturn_deg"] = psi
        chk("Угол бокового опрокидывания ≤ 63°", psi <= 63.0, f"{psi:.1f}°")
    else:
        tip = math.degrees(math.atan2(x_fwd - x_mg, H))
        out["tip_forward_deg"] = tip
        chk("Основные опоры впереди ЦМ на 16…25° (передняя центровка)", 16.0 <= tip <= 25.0, f"{tip:.1f}°")
        out["three_point_attitude_deg"] = math.degrees(math.atan2(H - 0.3, x_aux - x_mg))
    # винт
    p = ac.propulsion
    if p.type == "propeller":
        R = p.prop_diameter / 2
        x_p = prop_x_from_nose(ac)
        z_axis = H + p.thrust_line_z_m
        static_level = z_axis - R                       # в линии полёта (ось фюзеляжа горизонтальна)
        req = PROP_CLEAR_REQ[g.type]
        out["prop"] = {"x_m": x_p, "static_clearance_m": static_level, "required_m": req}
        chk(f"Зазор винта до земли ≥ {req:.2f} м (CS-23.925)", static_level >= req, f"{static_level:.2f} м")
        if x_p > x_mg:                                   # толкающий: касание при подъёме носа
            th_p = math.degrees(math.atan2(static_level, x_p - x_mg)) if static_level > 0 else 0.0
            out["prop"]["strike_attitude_deg"] = th_p
            chk("Угол касания винтом ≥ угла отрыва и посадки + 1°", th_p >= th_req + 1.0,
                f"{th_p:.1f}° (нужно ≥ {th_req + 1:.1f}°)")
        elif tri:                                        # тянущий: обжатие носовой опоры
            d_nose = static_level - 0.5 * ac.weights.gear_length_m * 0.3
            out["prop"]["clearance_nose_strut_flat_m"] = d_nose
            chk("Зазор винта при обжатой носовой опоре > 0", d_nose > 0, f"{d_nose:.2f} м")
    out["ok"] = all(x["ok"] for x in out["checks"])
    return out
