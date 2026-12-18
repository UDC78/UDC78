"""Модель исходных данных самолёта: загрузка/проверка JSON-проекта."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints


@dataclass
class HighLift:
    """Механизация крыла в конфигурации (прирост CLmax, CD0, сдвиг угла нулевой подъёмной силы)."""
    dCLmax: float = 0.0
    dCD0: float = 0.0
    dalpha0_deg: float = 0.0


@dataclass
class Wing:
    area: float = 16.2                 # м²
    span: float = 11.0                 # м
    taper: float = 0.6
    sweep_c4_deg: float = 0.0
    dihedral_deg: float = 3.0
    twist_tip_deg: float = -2.0        # отрицательная = аэродинамическая крутка (washout)
    incidence_deg: float = 1.5         # угол установки корневой хорды к оси фюзеляжа
    thickness_ratio: float = 0.12
    airfoil: str = "2412"              # профиль: NACA 4/5 ("2412", "23012"), имя из базы ("clarky"), файл .dat
    airfoil_clmax: float = 1.6
    korn_factor: float = 0.87          # 0.87 обычный, 0.95 суперкритический профиль
    x_le_root: float = 2.3             # м от носа фюзеляжа до передней кромки корня
    exposed_fraction: float = 0.88     # доля площади крыла вне фюзеляжа
    takeoff: HighLift = field(default_factory=lambda: HighLift(0.4, 0.010, -3.0))
    landing: HighLift = field(default_factory=lambda: HighLift(0.8, 0.045, -6.0))


@dataclass
class Tail:
    area: float = 3.0
    arm: float = 4.5                   # м, от АЦ крыла до АЦ оперения
    aspect_ratio: float = 4.0
    sweep_c4_deg: float = 5.0
    thickness_ratio: float = 0.10
    efficiency: float = 0.9            # скоростное торможение q_t/q


@dataclass
class Fuselage:
    length: float = 8.0
    diameter: float = 1.2
    tail_type: str = "conventional"    # conventional | T | twin_boom (две хвостовые балки)
    max_area: float = 0.0              # м², макс. площадь поперечного сечения (0 — оценка)
    wave_drag_efficiency: float = 2.0  # E_WD: 1 — тело Сирса–Хаака, ~1.8–2.2 истребители


@dataclass
class TailBooms:
    """Двухбалочная схема (fuselage.tail_type = "twin_boom"): балки от крыла к оперению.
    Плечо оперения редактируется полями htail.arm / vtail.arm (от фокуса крыла до фокуса оперения),
    балки удлиняются автоматически."""
    spacing_m: float = 2.0             # расстояние между осями балок (= размах ГО между балками)
    diameter_m: float = 0.12
    x_start_m: float = 0.0             # 0 — от передней кромки крыла в сечении балки
    z_offset_m: float = 0.0            # смещение осей балок по высоте от плоскости крыла
    htail_between_booms: bool = True   # ГО между балками (размах ГО = spacing_m)
    twin_fins: bool = True             # два киля на концах балок (площадь vtail делится пополам)
    material_density: float = 1600.0  # кг/м³ (углепластик; Al — 2780)
    material_E: float = 70e9           # Па
    sigma_allow: float = 350e6         # Па, допускаемое (разрушающее) напряжение
    min_wall_m: float = 0.001
    interference: float = 1.1          # Q для сопротивления балок


@dataclass
class Launch:
    """Пиротехнический (ракетный) старт: с направляющей (rail; длина 0 — безразбежный, ZLL)
    или ускорители при разбеге (ground, RATO/JATO)."""
    type: str = "none"                 # none | rail | ground
    launch_mass_kg: float = 0.0        # 0 — MTOW (без ускорителей)
    rail_length_m: float = 3.0
    rail_angle_deg: float = 15.0
    rail_friction: float = 0.05
    rail_height_m: float = 1.5         # высота среза направляющей над землёй
    mount_incidence_deg: float = 0.0   # угол установки самолёта на направляющей (к её оси)
    booster_count: int = 1
    booster_thrust_N: float = 0.0      # средняя тяга одного ускорителя
    booster_burn_s: float = 1.0
    thrust_profile: str = "flat"       # flat | progressive | regressive
    booster_angle_deg: float = 10.0    # наклон тяги к оси самолёта (+ — вверх)
    thrust_line_offset_m: float = 0.0  # расстояние линии тяги от ЦМ; + — кабрирующий момент
    booster_case_mass_kg: float = 0.0  # корпус (сбрасывается после выгорания)
    propellant_mass_kg: float = 0.0    # 0 — по удельному импульсу
    isp_s: float = 220.0               # удельный импульс твёрдого топлива
    jettison_delay_s: float = 0.3
    engine_on: bool = True             # маршевый двигатель на максимале во время старта
    engine_offset_m: float = 0.0       # смещение линии тяги маршевого двигателя (+ — кабрирование)
    autopilot: bool = True             # удержание угла тангажа рулём высоты
    pitch_hold_deg: float = 0.0        # 0 — угол направляющей
    elevator_max_deg: float = 20.0
    n_max_allow: float = 15.0          # допустимая продольная перегрузка (оборудование, конструкция)
    min_speed_factor: float = 1.1      # безопасная скорость = k·VS (взлётная конфигурация)
    sim_time_s: float = 8.0
    booster_x_m: float = -0.3          # ускоритель от ЦМ по оси (+ вперёд); высота — по линии тяги
    rail_z_m: float = -0.3             # плоскость опор направляющей ниже ЦМ
    monte_carlo_runs: int = 300        # статистические испытания полного расчёта пиростарта
    design_crosswind_ms: float = 7.0
    sites: list = field(default_factory=lambda: [[0.0, -40.0], [0.0, 45.0], [1500.0, 35.0], [3000.0, 25.0]])


@dataclass
class Gear:
    """Шасси для проверок касания винтом и хвостом, опрокидывания и углов отрыва."""
    type: str = "tricycle"             # tricycle | taildragger | none (старт с ПУ, посадка на парашюте)
    main_x_m: float = 0.0              # основные опоры от носа (0 — за задней центровкой по углу 16°)
    nose_x_m: float = 0.0              # носовая опора от носа (0 — 0.1·длины фюзеляжа)
    axis_height_m: float = 0.0         # высота оси фюзеляжа над землёй на стоянке (0 — gear_length + R фюзеляжа)
    track_m: float = 0.0               # колея (0 — 0.25·размаха, не более 3·диаметра фюзеляжа)


@dataclass
class Nacelles:
    count: int = 0
    length: float = 0.0
    diameter: float = 0.0


@dataclass
class Propulsion:
    type: str = "propeller"            # turbofan | afterburning | propeller
    engines: int = 1
    thrust_static_N: float = 0.0       # на двигатель (ТРДД)
    tsfc_per_hour: float = 0.65        # 1/ч, крейсерский удельный расход (ТРДД)
    lapse_exponent: float = 0.75       # T ~ sigma^n
    mach_lapse: float = 0.25           # T ~ (1 - k·M)
    power_kW: float = 120.0            # на двигатель (винтовой)
    prop_efficiency: float = 0.87      # КПД винта в полёте без профильных и волновых потерь
    prop_diameter: float = 1.9
    prop_chord_ratio: float = 0.08     # средняя хорда лопасти / диаметр
    prop_cd0: float = 0.010            # профильное сопротивление сечений лопасти
    prop_d_min: float = 0.0            # диапазон подбора диаметра винта, м (0 — 0.6·D)
    prop_d_max: float = 0.0            # (0 — 1.4·D)
    prop_sizing_goal: str = "climb"    # цель подбора: climb | takeoff | cruise | static
    placement: str = "tractor"         # винт: tractor — тянущий | pusher — толкающий (задний)
    prop_rpm: float = 2500.0
    engine_kind: str = "piston"        # для propeller: piston — ДВС | turboprop — ТВД
    supercharged: bool = False         # ДВС с наддувом: взлётная мощность до critical_altitude_m
    critical_altitude_m: float = 3000.0
    prop_blades: int = 2
    figure_of_merit: float = 0.72      # качество винта на месте без профильных и волновых потерь
    prop_rotation: str = "right"       # right — по часовой стрелке, вид сзади
    prop_x_m: float = 0.0              # плоскость винта от носа фюзеляжа (0 — нос / хвост по placement)
    thrust_line_z_m: float = 0.0       # линия тяги выше ЦМ (+) / ниже (−), м
    bsfc_kg_per_kWh: float = 0.28
    reverse_thrust_fraction: float = 0.0
    throttle_ratio: float = 1.07       # ТРДДФ: отношение θ0 перелома характеристики (Mattingly)
    dry_fraction: float = 0.6          # ТРДДФ: тяга «максимал» / «полный форсаж» у земли
    tsfc_scale: float = 1.0            # ТРДДФ: поправка к удельным расходам Mattingly


@dataclass
class Mass:
    mtow: float = 1100.0
    mlw: float = 1100.0
    oew: float = 750.0
    max_fuel: float = 150.0
    max_payload: float = 300.0
    seats: int = 4
    cg_fwd: float = 0.15               # доли САХ
    cg_aft: float = 0.32


@dataclass
class Operations:
    certification: str = "CS-23"       # CS-23 | CS-25 | MIL
    aircraft_class: str = "I"          # MIL-F-8785C: I лёгкий, II средний, III тяжёлый, IV манёвренный
    n_limit_pos: float = 0.0           # 0 — по нормам; для MIL обязательно (напр. 9)
    n_limit_neg: float = 0.0
    combat_altitude_m: float = 0.0     # высота для анализа манёвренности (0 — 0.5·H крейс.)
    cruise_mach: float = 0.0           # если 0 — используется cruise_tas_kt
    cruise_tas_kt: float = 120.0
    cruise_altitude_m: float = 2500.0
    mmo: float = 0.0                   # 0 — не ограничено
    vmo_kt: float = 160.0              # EAS (≈ VC)
    field_elevation_m: float = 0.0
    runway_mu: float = 0.03
    brake_mu: float = 0.4
    wing_height_m: float = 1.0
    reserve_fuel_fraction: float = 0.10
    climb_fuel_fraction: float = 0.03
    misc_drag_fraction: float = 0.10   # утечки, щели, антенны, неубираемое шасси
    stall_warning_margin: float = 1.07


@dataclass
class Material:
    name: str = "Al 2024-T3"
    E: float = 72.4e9
    G: float = 27.6e9
    nu: float = 0.33
    rho: float = 2780.0
    sigma_ult: float = 483e6
    sigma_yield: float = 345e6


@dataclass
class Structure:
    material: Material = field(default_factory=Material)
    front_spar: float = 0.15
    rear_spar: float = 0.65
    box_height_factor: float = 0.90    # высота кессона / max толщина профиля
    skin_t_root: float = 0.0016
    skin_t_tip: float = 0.0008
    web_t_root: float = 0.003
    web_t_tip: float = 0.0012
    spar_cap_area_root: float = 0.0    # м², площадь одного пояса лонжерона у корня (4 пояса)
    spar_cap_area_tip: float = 0.0
    stringer_factor: float = 1.4       # «размазанные» стрингеры: t_eff = k·t_skin
    stringer_pitch: float = 0.12
    elastic_axis: float = 0.40         # доля хорды
    wing_mass: float = 110.0           # кг, всё крыло
    fuel_span_fraction: float = 0.6
    point_masses: list = field(default_factory=list)  # [{"y": м, "mass": кг}]
    cg_offset: float = 0.05            # ЦМ сечения позади упругой оси, доля хорды (флаттер)
    structural_damping: float = 0.03   # g конструкции для V-g
    safety_factor: float = 1.5
    n_elements: int = 30


@dataclass
class Inertia:
    """Моменты инерции, кг·м² (0 — оценка по безразмерным радиусам инерции Roskam)."""
    Ixx: float = 0.0
    Iyy: float = 0.0
    Izz: float = 0.0
    Ixz: float = 0.0


@dataclass
class Controls:
    stabilator: bool = False           # цельноповоротный стабилизатор
    elevator_tau: float = 0.45         # эффективность руля высоты dα/dδ
    aileron_eta_in: float = 0.55       # начало элерона, доля полуразмаха
    aileron_eta_out: float = 0.95
    aileron_tau: float = 0.40
    rudder_tau: float = 0.50
    max_elevator_deg: float = 25.0
    max_aileron_deg: float = 20.0
    max_rudder_deg: float = 30.0


@dataclass
class Requirements:
    """Требования для constraint-анализа (0 — не учитывать)."""
    takeoff_ground_roll_m: float = 0.0
    landing_ground_roll_m: float = 0.0
    cruise_mach: float = 0.0
    cruise_altitude_m: float = 0.0
    turn_n: float = 0.0
    turn_mach: float = 0.0
    turn_altitude_m: float = 0.0
    ps_ms: float = 0.0
    ps_mach: float = 0.0
    ps_altitude_m: float = 0.0
    ceiling_m: float = 0.0
    supercruise_mach: float = 0.0
    supercruise_altitude_m: float = 0.0
    combat_weight_fraction: float = 0.85


@dataclass
class Mission:
    """Профиль полёта: список сегментов. Типы: warmup_takeoff, climb, cruise (distance_km | radius),
    loiter (minutes), combat (minutes, mach, altitude_m, setting), drop (mass_kg), descent, landing,
    reserve (minutes)."""
    name: str = "Типовой полёт"
    segments: list = field(default_factory=lambda: [
        {"type": "warmup_takeoff"}, {"type": "climb"},
        {"type": "cruise", "distance_km": "radius"}, {"type": "loiter", "minutes": 20},
        {"type": "cruise", "distance_km": "radius"}, {"type": "descent"}, {"type": "landing"},
        {"type": "reserve", "minutes": 30}])
    payload_kg: float = -1.0           # −1 — максимальная коммерческая нагрузка


@dataclass
class Fatigue:
    spectrum: str = "auto"             # fighter | transport | general | auto
    design_life_hours: float = 8000.0
    scatter_factor: float = 4.0
    kt: float = 3.0                    # коэффициент концентрации напряжений в зоне отверстия
    sn_sigma_f: float = 1466e6         # Басквин: σa = σf'·(2N)^b (гладкий образец)
    sn_b: float = -0.143
    paris_C: float = 5.0e-11           # м/цикл, ΔK в МПа·√м
    paris_m: float = 3.2
    K_IC: float = 29.0                 # МПа·√м
    initial_flaw_mm: float = 1.27      # исходный дефект (JSSG-2006 / MIL-A-83444)
    beta_geometry: float = 1.12


@dataclass
class Weights:
    """Данные для весового анализа класса II (Raymer)."""
    method: str = "auto"               # fighter | transport | general | auto
    engine_dry_mass_kg: float = 0.0    # на двигатель (0 — оценка по тяге/мощности)
    avionics_mass_kg: float = 50.0     # неустановленная масса оборудования
    crew: int = 1
    gear_length_m: float = 1.2
    fuel_tanks: int = 3
    variable_sweep: bool = False


@dataclass
class Meta:
    company: str = "AeroCalc Engineering"
    client: str = ""                   # заказчик / программа
    project: str = ""
    engineer: str = ""
    revision: str = "A"
    notes: str = ""


@dataclass
class Component:
    """Дополнительный элемент из 3D-модели (STL/OBJ): подвесной бак, контейнер, антенна, обтекатель,
    либо произвольная модель для визуализации.
    kind: store — подвесной груз (Q = 1.3…1.5), body — элемент планера, visual — только показ."""
    name: str = "Элемент"
    file: str = ""                     # путь к STL/OBJ (относительно JSON самолёта)
    data: str = ""                     # либо содержимое файла в base64 (REST API)
    format: str = ""                   # stl | obj (по расширению файла, если не задано)
    units: str = "m"                   # m | mm | cm | in | ft — единицы модели
    position: list = field(default_factory=lambda: [0.0, 0.0, 0.0])     # м, связанная СК самолёта
    rotation_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # вокруг x, y, z
    scale: float = 1.0
    mirror_y: bool = False             # добавить симметричный элемент на левой консоли
    kind: str = "store"
    flow: bool = True                  # учитывать в 3D-расчёте обтекания (панельный метод)
    drag: bool = True                  # добавлять к CD0
    interference: float = 1.3          # коэффициент интерференции Q (Raymer)


@dataclass
class Aircraft:
    name: str = "Aircraft"
    description: str = ""
    wing: Wing = field(default_factory=Wing)
    htail: Tail = field(default_factory=Tail)
    vtail: Tail = field(default_factory=lambda: Tail(area=1.6, arm=4.8, aspect_ratio=1.5,
                                                     sweep_c4_deg=30.0))
    fuselage: Fuselage = field(default_factory=Fuselage)
    nacelles: Nacelles = field(default_factory=Nacelles)
    propulsion: Propulsion = field(default_factory=Propulsion)
    mass: Mass = field(default_factory=Mass)
    operations: Operations = field(default_factory=Operations)
    structure: Structure = field(default_factory=Structure)
    inertia: Inertia = field(default_factory=Inertia)
    controls: Controls = field(default_factory=Controls)
    requirements: Requirements = field(default_factory=Requirements)
    mission: Mission = field(default_factory=Mission)
    fatigue: Fatigue = field(default_factory=Fatigue)
    weights: Weights = field(default_factory=Weights)
    gear: Gear = field(default_factory=Gear)
    tail_booms: TailBooms = field(default_factory=TailBooms)
    launch: Launch = field(default_factory=Launch)
    components: list[Component] = field(default_factory=list)
    meta: Meta = field(default_factory=Meta)

    # --- сериализация -------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict, base_dir: str | Path | None = None) -> "Aircraft":
        ac = _build(cls, data, "aircraft")
        if base_dir is None:
            return ac
        ac._base_dir = str(Path(base_dir).resolve())       # для относительных путей 3D-моделей
        af = ac.wing.airfoil
        if af.lower().endswith(".dat") and not Path(af).is_absolute():
            cand = Path(ac._base_dir) / af                 # файл профиля рядом с исходными данными
            if cand.exists():
                ac.wing.airfoil = str(cand)
        return ac

    @classmethod
    def load(cls, path: str | Path) -> "Aircraft":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f), Path(path).resolve().parent)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                              encoding="utf-8")

    # --- проверка -----------------------------------------------------
    def validate(self) -> list[str]:
        """Возвращает список предупреждений; бросает ValueError при грубых ошибках."""
        err, warn = [], []
        w, m, p = self.wing, self.mass, self.propulsion
        try:
            from .airfoils import get_airfoil
            afp = get_airfoil(w.airfoil).properties()
            if abs(afp["thickness"] - w.thickness_ratio) > 0.015:
                warn.append(f"wing.thickness_ratio = {w.thickness_ratio:.3f}, а толщина профиля {afp['name']} — "
                            f"{afp['thickness']:.3f}: задайте одинаково (aerocalc airfoil-use задаёт оба)")
        except ValueError as e:
            err.append(f"wing.airfoil: {e}")
        for name, val in [("wing.area", w.area), ("wing.span", w.span), ("mass.mtow", m.mtow),
                          ("mass.oew", m.oew), ("fuselage.length", self.fuselage.length)]:
            if not val > 0:
                err.append(f"{name} должно быть > 0")
        if not 0.05 <= w.taper <= 1.0:
            err.append("wing.taper должно быть в диапазоне 0.05…1")
        if p.type not in ("turbofan", "afterburning", "propeller"):
            err.append("propulsion.type: turbofan | afterburning | propeller")
        if p.type in ("turbofan", "afterburning") and p.thrust_static_N <= 0:
            err.append("propulsion.thrust_static_N должно быть > 0 для ТРДД")
        if p.type == "propeller" and p.power_kW <= 0:
            err.append("propulsion.power_kW должно быть > 0 для винтового самолёта")
        if p.placement not in ("tractor", "pusher"):
            err.append("propulsion.placement: tractor | pusher")
        if p.engine_kind not in ("piston", "turboprop"):
            err.append("propulsion.engine_kind: piston | turboprop")
        if p.prop_rotation not in ("right", "left"):
            err.append("propulsion.prop_rotation: right | left")
        if p.prop_sizing_goal not in ("climb", "takeoff", "cruise", "static"):
            err.append("propulsion.prop_sizing_goal: climb | takeoff | cruise | static")
        if p.type == "propeller" and not (p.prop_diameter > 0 and 0 < p.prop_chord_ratio < 0.3 and p.prop_cd0 >= 0):
            err.append("propulsion: prop_diameter > 0, prop_chord_ratio 0…0.3, prop_cd0 ≥ 0")
        if self.gear.type not in ("tricycle", "taildragger", "none"):
            err.append("gear.type: tricycle | taildragger | none")
        if self.operations.certification not in ("CS-23", "CS-25", "MIL"):
            err.append("operations.certification: CS-23 | CS-25 | MIL")
        if self.operations.certification == "MIL" and self.operations.n_limit_pos <= 0:
            err.append("для MIL задайте operations.n_limit_pos")
        if self.fuselage.tail_type not in ("conventional", "T", "twin_boom"):
            err.append("fuselage.tail_type: conventional | T | twin_boom")
        tb = self.tail_booms
        if self.fuselage.tail_type == "twin_boom":
            if not 0 < tb.spacing_m < w.span:
                err.append("tail_booms.spacing_m должно быть > 0 и меньше размаха крыла")
            if not tb.diameter_m > 0:
                err.append("tail_booms.diameter_m должно быть > 0")
        if self.htail.arm <= 0 or self.vtail.arm <= 0:
            err.append("htail.arm и vtail.arm (плечи оперения) должны быть > 0")
        L = self.launch
        if L.type not in ("none", "rail", "ground"):
            err.append("launch.type: none | rail | ground")
        if L.type != "none":
            if L.booster_thrust_N <= 0 or L.booster_burn_s <= 0 or L.booster_count < 1:
                err.append("launch: задайте booster_thrust_N > 0, booster_burn_s > 0, booster_count ≥ 1")
            if L.thrust_profile not in ("flat", "progressive", "regressive"):
                err.append("launch.thrust_profile: flat | progressive | regressive")
            if L.type == "rail" and not (L.rail_length_m >= 0 and 0 <= L.rail_angle_deg < 80):
                err.append("launch: rail_length_m ≥ 0, rail_angle_deg 0…80")
        for i, c in enumerate(self.components):
            if c.kind not in ("store", "body", "visual"):
                err.append(f"components[{i}].kind: store | body | visual")
            if not (c.file or c.data):
                err.append(f"components[{i}]: задайте file (STL/OBJ) или data (base64)")
            if len(c.position) != 3 or len(c.rotation_deg) != 3:
                err.append(f"components[{i}]: position и rotation_deg — по 3 числа")
            if not c.scale > 0:
                err.append(f"components[{i}].scale должно быть > 0")
        if err:
            raise ValueError("; ".join(err))
        if m.mlw > m.mtow:
            warn.append("MLW больше MTOW")
        if m.oew + m.max_payload + m.max_fuel < m.mtow:
            warn.append("OEW + max payload + max fuel < MTOW: MTOW недостижим")
        if m.oew + m.max_payload > m.mtow:
            warn.append("OEW + max payload > MTOW")
        ar = w.span ** 2 / w.area
        if not 1.5 <= ar <= 15:
            warn.append(f"Необычное удлинение крыла AR = {ar:.1f}")
        if self.operations.cruise_mach == 0 and self.operations.cruise_tas_kt <= 0:
            warn.append("Не задана крейсерская скорость")
        return warn


def _build(cls, data: Any, path: str):
    if not isinstance(data, dict):
        raise ValueError(f"{path}: ожидается объект JSON")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{path}: неизвестные поля {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        t = hints[k]
        if is_dataclass(t):
            kwargs[k] = _build(t, v, f"{path}.{k}")
        elif get_origin(t) is list and get_args(t) and is_dataclass(get_args(t)[0]):
            if not isinstance(v, list):
                raise ValueError(f"{path}.{k}: ожидается список")
            kwargs[k] = [_build(get_args(t)[0], x, f"{path}.{k}[{i}]") for i, x in enumerate(v)]
        elif t in (float,) and isinstance(v, (int, float)):
            kwargs[k] = float(v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def cruise_speed(ac: Aircraft) -> float:
    """Крейсерская истинная скорость, м/с."""
    from .atmosphere import isa
    from .units import KT
    op = ac.operations
    if op.cruise_mach > 0:
        return op.cruise_mach * isa(op.cruise_altitude_m).a
    return op.cruise_tas_kt * KT


def deg(x: float) -> float:
    return math.radians(x)
