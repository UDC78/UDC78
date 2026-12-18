"""Сводная ведомость характеристик самолёта: все расчётные параметры по разделам (для отчёта и CSV)."""
from __future__ import annotations

import math

KT = 0.514444

# (раздел, параметр, путь в результатах, единица, множитель)
SPEC = [
    ("Геометрия", "Площадь крыла", "input.wing.area", "м²", 1),
    ("Геометрия", "Размах крыла", "input.wing.span", "м", 1),
    ("Геометрия", "Удлинение крыла", "aero.aspect_ratio", "", 1),
    ("Геометрия", "САХ", "aero.mac", "м", 1),
    ("Геометрия", "Корневая / концевая хорда", ("aero.root_chord", "aero.tip_chord"), "м", 1),
    ("Геометрия", "Стреловидность по передней кромке", "aero.sweep_le_deg", "°", 1),
    ("Геометрия", "Длина / диаметр фюзеляжа", ("input.fuselage.length", "input.fuselage.diameter"), "м", 1),
    ("Геометрия", "Площадь ГО / ВО", ("input.htail.area", "input.vtail.area"), "м²", 1),
    ("Геометрия", "Плечо ГО / ВО", ("tail.htail_arm_m", "tail.vtail_arm_m"), "м", 1),
    ("Геометрия", "Коэффициенты статического момента ГО / ВО", ("stability.VH", "stability.VV"), "", 1),
    ("Геометрия", "Омываемая площадь: крыло / фюзеляж",
     ("aero.wetted_areas.wing", "aero.wetted_areas.fuselage"), "м²", 1),
    ("Массы", "Максимальная взлётная масса", "input.mass.mtow", "кг", 1),
    ("Массы", "Масса пустого (задано / оценка)", ("input.mass.oew", "design.weights.empty_mass_estimate_kg"), "кг", 1),
    ("Массы", "Масса конструкции (оценка)", "design.weights.structure_kg", "кг", 1),
    ("Массы", "Топливо / полезная нагрузка (макс.)", ("input.mass.max_fuel", "input.mass.max_payload"), "кг", 1),
    ("Массы", "Удельная нагрузка на крыло", "maneuver.wing_loading_kg_m2", "кг/м²", 1),
    ("Массы", "Тяговооружённость у земли", "maneuver.thrust_to_weight_sl", "", 1),
    ("Массы", "Центровки (передняя / задняя)", ("input.mass.cg_fwd", "input.mass.cg_aft"), "% САХ", 100),
    ("Аэродинамика", "CD0 (крейсер)", "aero.cd0_cruise", "", 1),
    ("Аэродинамика", "Коэффициент Освальда", "aero.oswald_e", "", 1),
    ("Аэродинамика", "Максимальное качество / при CL", ("aero.ld_max", "aero.cl_ld_max"), "", 1),
    ("Аэродинамика", "CLα самолёта", "aero.cl_alpha_aircraft_per_rad", "1/рад", 1),
    ("Аэродинамика", "CLmax: чистое / взлёт / посадка",
     ("aero.clmax.clean", "aero.clmax.takeoff", "aero.clmax.landing"), "", 1),
    ("Аэродинамика", "Критический угол атаки: чистое / посадка",
     ("aero.alpha_stall_deg.clean", "aero.alpha_stall_deg.landing"), "°", 1),
    ("Аэродинамика", "Число Маха кризиса (CL = 0.4)", "aero.mach_dd_at_cl_0.4", "", 1),
    ("Силовая установка", "Тяга на месте (H = 0)", "propulsion.static_thrust_sl_N", "Н", 1),
    ("Силовая установка", "Мощность на валу (у земли / крейсер)",
     ("propulsion.propeller.static.power_kW", "propulsion.propeller.cruise.power_kW"), "кВт", 1),
    ("Силовая установка", "КПД винта в крейсере", "propulsion.propeller.cruise.eta", "", 1),
    ("Силовая установка", "Поступь J / CT / CP в крейсере",
     ("propulsion.propeller.cruise.J", "propulsion.propeller.cruise.CT", "propulsion.propeller.cruise.CP"), "", 1),
    ("Силовая установка", "М конца лопасти: на месте / в крейсере",
     ("propulsion.propeller.static.tip_mach", "propulsion.propeller.cruise.tip_mach"), "", 1),
    ("Силовая установка", "Диаметр винта: текущий / рекомендуемый",
     ("prop_sizing.current.diameter_m", "prop_sizing.recommended_m"), "м", 1),
    ("Силовая установка", "Допустимый диаметр винта (мин / макс)",
     ("prop_sizing.feasible_range_m.0", "prop_sizing.feasible_range_m.1"), "м", 1),
    ("Силовая установка", "Крутящий момент винта (взлёт)", "propulsion.propeller.static.torque_Nm", "Н·м", 1),
    ("Силовая установка", "Нагрузка на диск / на мощность",
     ("propulsion.propeller.disc_loading_N_m2", "propulsion.propeller.power_loading_kg_kW"), "Н/м² / кг/кВт", 1),
    ("Скорости", "VS1 / VS0 (EAS)", ("performance.v_speeds_kt.VS1_clean", "performance.v_speeds_kt.VS0_landing"),
     "kt", 1),
    ("Скорости", "VR / VLOF / V2", ("performance.v_speeds_kt.VR", "performance.v_speeds_kt.VLOF",
                                   "performance.v_speeds_kt.V2"), "kt", 1),
    ("Скорости", "VREF / VA / VMO", ("performance.v_speeds_kt.VREF", "performance.v_speeds_kt.VA_manoeuvre",
                                    "performance.v_speeds_kt.VMO_VC"), "kt", 1),
    ("Скорости", "Наивыгоднейшая (мин. сопр.) / экономическая (мин. мощн.)",
     ("performance.v_speeds_kt.VMD_min_drag", "performance.v_speeds_kt.VMP_min_power"), "kt", 1),
    ("Скорости", "VB / VC / VD (нормы)", ("loads.speeds_kt.VB", "loads.speeds_kt.VC", "loads.speeds_kt.VD"), "kt", 1),
    ("ЛТХ", "Крейсер: скорость / высота", ("performance.cruise.V_tas_kt", "performance.cruise.h_m"), "kt / м", 1),
    ("ЛТХ", "Крейсер: качество / расход", ("performance.cruise.L_D", "performance.cruise.fuel_flow_kg_h"),
     "— / кг/ч", 1),
    ("ЛТХ", "Удельная дальность", "performance.cruise.specific_range_km_per_kg", "км/кг", 1),
    ("ЛТХ", "Потолок: практический / теоретический",
     ("performance.climb.ceiling_service_m", "performance.climb.ceiling_absolute_m"), "м", 1),
    ("ЛТХ", "Продолжительность / на скорости", ("performance.endurance.endurance_h", "performance.endurance.speed_kt"),
     "ч / kt", 1),
    ("ЛТХ", "Дальность по задаче", "design.mission.result_km", "км", 1),
    ("ЛТХ", "Установившийся вираж: угл. скорость / при V",
     ("performance.turn.max_sustained_turn_rate_deg_s", "performance.turn.at_speed_kt"), "°/с / kt", 1),
    ("ЛТХ", "Планирование: качество / мин. вертикальная скорость",
     ("performance.glide.best_glide_ratio", "performance.glide.min_sink_ms_sl"), "— / м/с", 1),
    ("Взлёт и посадка", "Разбег / взлётная дистанция",
     ("performance.takeoff.ground_roll_m", "performance.takeoff.field_length_m"), "м", 1),
    ("Взлёт и посадка", "Градиент набора после взлёта", "performance.takeoff.climb_gradient_pct", "%", 1),
    ("Взлёт и посадка", "Пробег / посадочная дистанция",
     ("performance.landing.braking_m", "performance.landing.field_length_m"), "м", 1),
    ("Взлёт и посадка", "Угол тангажа на отрыве / касании",
     ("ground.liftoff_attitude_deg", "ground.touchdown_attitude_deg"), "°", 1),
    ("Взлёт и посадка", "Угол касания хвостом", "ground.tail_strike_deg", "°", 1),
    ("Взлёт и посадка", "Зазор винта до земли / угол касания винтом",
     ("ground.prop.static_clearance_m", "ground.prop.strike_attitude_deg"), "м / °", 1),
    ("Взлёт и посадка", "Угол опрокидывания на хвост / вбок", ("ground.tip_back_deg", "ground.overturn_deg"), "°", 1),
    ("Нагрузки", "Эксплуатационная перегрузка (+ / −)", ("loads.n_limit_pos", "loads.n_limit_neg"), "", 1),
    ("Нагрузки", "Перегрузка от порыва на VC", "loads.n_gust_VC", "", 1),
    ("Нагрузки", "Расчётная / разрушающая перегрузка", ("loads.n_design_limit", "loads.n_ultimate"), "", 1),
    ("Прочность", "Заключение по крылу", "structures.status", "", None),
    ("Прочность", "Расчётный случай", "structures.critical_case", "", None),
    ("Прочность", "Частоты: изгиб / кручение", ("structures.f_bending1_hz", "structures.f_torsion1_hz"), "Гц", 1),
    ("Прочность", "Скорость дивергенции / требуется",
     ("structures.divergence_speed_eas_kt", "structures.divergence_required_kt"), "kt", 1),
    ("Прочность", "Масса кессона (МКЭ)", "structures.box_structural_mass_kg", "кг", 1),
    ("Аэроупругость", "Скорость флаттера / требуется",
     ("flutter.flutter_speed_eas_kt", "flutter.required_eas_kt"), "kt EAS", 1),
    ("Ресурс", "Безопасный ресурс / назначенный", ("fatigue.safe_life_h", "fatigue.design_life_h"), "ч", 1),
    ("Ресурс", "Критическая трещина / интервал осмотров",
     ("fatigue.crack.a_crit_mm", "fatigue.crack.inspection_interval_h"), "мм / ч", 1),
    ("Устойчивость", "Фокус самолёта (без винта / на взлётной мощности)",
     ("stability.neutral_point_mac", "stability.power.neutral_point_power_on_mac"), "% САХ", 100),
    ("Устойчивость", "Запас устойчивости: передняя / задняя центровка",
     ("stability.static_margin_fwd", "stability.static_margin_aft"), "% САХ", 100),
    ("Устойчивость", "Запас на задней центровке на взлётной мощности",
     "stability.power.static_margin_aft_power_on", "% САХ", 100),
    ("Устойчивость", "Cmα (задняя центровка)", "stability.cm_alpha_aft_cg", "1/рад", 1),
    ("Устойчивость", "dε/dα (без винта / с обдувом)",
     ("stability.downwash_gradient", "stability.power.downwash_gradient_power_on"), "", 1),
    ("Устойчивость", "Винт: сдвиг фокуса (нормальная сила / обдув ГО / линия тяги)",
     ("stability.power.dh_prop", "stability.power.dh_slipstream", "stability.power.dh_thrust_line"), "% САХ", 100),
    ("Устойчивость", "Винт: ΔCnβ", "stability.power.dCn_beta_prop", "1/рад", 1),
    ("Сваливание", "Начало срыва по размаху (η)", "stall.critical_section.eta_onset", "", 1),
    ("Сваливание", "Характер срыва", "stall.critical_section.pattern", "", None),
    ("Манёвренность", "Предельная / установившаяся угл. скорость разворота",
     ("maneuver.doghouse.max_instantaneous_rate.deg_s", "maneuver.doghouse.max_sustained_rate.deg_s"), "°/с", 1),
    ("Манёвренность", "Скорость манёвра (corner speed)", "maneuver.doghouse.corner_speed_kt", "kt", 1),
    ("Управляемость", "Худший уровень по MIL-F-8785C (с САУ)",
     "summary.Худший уровень управляемости (с САУ), MIL-F-8785C", "", 1),
    ("Управляемость", "САУ/ЭДСУ нужна на режимах", "summary.Нужна САУ/ЭДСУ на режимах", "", None),
    ("Пиростарт", "Итог полного расчёта", "pyro.summary.Итог", "", None),
    ("Пиростарт", "Скорость схода / к выгоранию", ("pyro.nominal.exit.V_kt", "pyro.nominal.burnout.V_kt"), "kt", 1),
    ("Пиростарт", "Перегрузка nx max", "pyro.nominal.n_x_max", "", 1),
    ("Пиростарт", "Допустимый боковой ветер", "pyro.crosswind.allowed_ms", "м/с", 1),
    ("Пиростарт", "Вероятность успеха (нижняя граница 95 %)", "pyro.monte_carlo.probability_low95", "", 1),
    ("Пиростарт", "Зона падения корпуса / опасная зона струи",
     ("pyro.safety_zone.recommended_zone_m", "pyro.checks.jet_zone.length_m"), "м", 1),
    ("Ветер и турбулентность", "Δn в порыве на VC: расчёт / формула Пратта",
     ("wind.vertical_gust.rows.1.dn_peak", "wind.vertical_gust.rows.1.dn_pratt"), "", 1),
    ("Ветер и турбулентность", "Крен / скольжение в боковом порыве на VC",
     ("wind.lateral_gust.phi_peak_deg", "wind.lateral_gust.beta_peak_deg"), "°", 1),
    ("Ветер и турбулентность", "Сдвиг ветра на заходе: Vmin/VS0 / потеря высоты",
     ("wind.wind_shear.V_min_over_VS0", "wind.wind_shear.h_loss_m"), "— / м", 1),
    ("Ветер и турбулентность", "СКО Δn: умеренная турбулентность, заход / крейсер",
     ("wind.turbulence.1.n_rms", "wind.turbulence.4.n_rms"), "", 1),
    ("Ветер и турбулентность", "Предельный боковой ветер на посадке / требуемый 0.2·VS0",
     ("wind.crosswind.limit_ms", "wind.crosswind.required_ms"), "м/с", 1),
    ("Ветер и турбулентность", "Стоянка: ветер отрыва / опрокидывания (пустой)",
     ("wind.parked.wind_lift_empty_ms", "wind.parked.wind_overturn_ms"), "м/с", 1),
]


def _get(r, path):
    """Значение по пути через точку; ключи с точкой внутри (mach_dd_at_cl_0.4) тоже находятся."""
    o, parts = r, path.split(".")
    i = 0
    while i < len(parts):
        if isinstance(o, list) and parts[i].isdigit():
            k = int(parts[i])
            o, i = (o[k] if k < len(o) else None), i + 1
            continue
        if not isinstance(o, dict):
            return None
        for j in range(len(parts), i, -1):
            k = ".".join(parts[i:j])
            if k in o:
                o, i = o[k], j
                break
        else:
            return None
    return o


def _fmt(v, k):
    if v is None:
        return None
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        x = v * (k or 1)
        if not math.isfinite(x):
            return "∞"
        a = abs(x)
        return f"{x:.0f}" if a >= 100 else f"{x:.1f}" if a >= 10 else f"{x:.2f}" if a >= 0.1 else f"{x:.4f}"
    return str(v)


def datasheet(r: dict, ac=None) -> list[dict]:
    rows = []
    for group, name, path, unit, k in SPEC:
        paths = path if isinstance(path, tuple) else (path,)
        vals = [_fmt(_get(r, p), k) for p in paths]
        if all(v is None for v in vals):
            continue
        rows.append({"group": group, "parameter": name, "value": " / ".join(v if v is not None else "—" for v in vals),
                     "unit": unit})
    return rows
