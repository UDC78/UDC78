"""Исходные данные расчёта пиротехнического старта.

Файл JSON содержит только то, что нужно для старта: массово-инерционные и аэродинамические
характеристики самолёта во взлётной конфигурации, пусковую установку, пороховой двигатель
(ускоритель), условия старта, требования и параметры статистического разброса.
Характеристики самолёта можно задать вручную или получить из полной модели AeroCalc
(``aircraft_file`` или команда ``aerocalc pyro-init``).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..model import _build


@dataclass
class AircraftData:
    """Самолёт во взлётной конфигурации (без ускорителя). Углы — относительно хорды крыла."""
    name: str = ""
    mass_kg: float = 180.0
    Iyy_kgm2: float = 0.0              # 0 — оценка по массе и длине
    length_m: float = 2.6              # для оценки Iyy
    wing_area_m2: float = 3.0
    mac_m: float = 0.57
    wing_incidence_deg: float = 2.0    # установочный угол крыла к оси самолёта
    CL_alpha: float = 5.3              # 1/рад
    alpha0_deg: float = -8.0           # угол нулевой подъёмной силы крыла (взлётная механизация)
    CLmax: float = 1.7
    alpha_stall_deg: float = 0.0       # 0 — по CLmax/CLα + 2°
    CD0: float = 0.04
    k_induced: float = 0.04
    Cm_alpha: float = -1.1             # 1/рад (при расчётной центровке)
    Cm_q: float = -12.0                # 1/рад
    Cm_de: float = -1.2                # 1/рад
    CL_de: float = 0.3                 # 1/рад
    elevator_max_deg: float = 20.0
    trim_speed_ms: float = 0.0         # скорость балансировки при δв = 0 (0 — k·VS)
    engine_on: bool = True
    engine_thrust_static_N: float = 0.0
    engine_thrust_slope_Ns_m: float = 0.0   # dT/dV, Н/(м/с) (винт: < 0)
    engine_offset_m: float = 0.0       # плечо тяги маршевого двигателя (+ — кабрирует)
    # боковое движение
    span_m: float = 5.4
    Ixx_kgm2: float = 0.0              # 0 — оценка
    Izz_kgm2: float = 0.0
    CY_beta: float = -0.35             # 1/рад
    Cl_beta: float = -0.08
    Cn_beta: float = 0.06
    Cl_p: float = -0.45
    Cn_p: float = -0.03
    Cl_r: float = 0.12
    Cn_r: float = -0.10
    Cl_da: float = 0.15
    Cn_da: float = -0.01
    CY_dr: float = 0.10
    Cn_dr: float = -0.05
    Cl_dr: float = 0.005
    aileron_max_deg: float = 20.0
    rudder_max_deg: float = 25.0
    # оперение относительно ЦМ (для попадания струи и отделения корпуса ускорителя)
    tail_x_m: float = -2.2             # фокус ГО (− — позади ЦМ)
    tail_z_m: float = 0.15             # высота ГО над ЦМ
    tail_chord_m: float = 0.35


@dataclass
class Engine:
    """Маршевый двигатель.

    linear — тяга T0 + dT/dV·V из блока aircraft (engine_thrust_static_N, engine_thrust_slope_Ns_m);
    piston — поршневой ДВС с воздушным винтом: мощность по высоте и температуре воздуха,
    тяга винта по теории идеального пропеллера, реактивный момент, обдув оперения.
    """
    type: str = "linear"               # linear | piston
    placement: str = "tractor"         # tractor — тянущий винт (спереди) | pusher — толкающий (сзади)
    power_kW: float = 28.0             # взлётная мощность у земли (МСА)
    rpm: float = 6000.0                # обороты винта
    prop_diameter_m: float = 0.85
    prop_efficiency: float = 0.85      # КПД винта в полёте без профильных и волновых потерь
    figure_of_merit: float = 0.72      # качество винта на месте без профильных и волновых потерь
    prop_blades: int = 2
    prop_chord_ratio: float = 0.08     # средняя хорда лопасти / диаметр
    prop_cd0: float = 0.010            # профильное сопротивление сечений лопасти
    rotation: str = "right"            # right — по часовой стрелке, вид сзади | left
    supercharged: bool = False         # наддув: взлётная мощность до critical_altitude_m
    critical_altitude_m: float = 3000.0
    x_m: float = 0.0                   # диск винта от ЦМ, + — вперёд (0 — ±0.45·длины по placement)
    z_m: float = 0.0                   # ось винта над ЦМ
    thrust_angle_deg: float = 0.0      # наклон оси винта вверх к оси самолёта
    slipstream_coverage: float = -1.0  # доля обдува рулей струёй винта (−1 — тянущий 0.6, толкающий 0)


@dataclass
class Launcher:
    """Пусковая установка (направляющая)."""
    rail_length_m: float = 3.0         # 0 — безразбежный старт (ZLL)
    angle_deg: float = 15.0
    height_m: float = 1.6              # высота среза направляющей над землёй
    friction: float = 0.05
    mount_incidence_deg: float = 2.0   # угол оси самолёта к направляющей
    shoe_front_m: float = 0.25         # положение передней опоры (ползуна) от ЦМ, + — вперёд
    shoe_rear_m: float = -0.35         # положение задней опоры от ЦМ
    rail_z_m: float = -0.3             # плоскость опор (направляющей) ниже ЦМ, связанные оси
    # прочность направляющей (0 — не проверять): консольный вылет за опорой ПУ
    rail_overhang_m: float = 0.0
    rail_EI_Nm2: float = 0.0
    rail_W_m3: float = 0.0             # момент сопротивления сечения
    rail_sigma_allow_MPa: float = 200.0


@dataclass
class Propellant:
    """Смесевое/баллиститное твёрдое топливо."""
    name: str = "смесевое ПХА/ПБ (условное)"
    density: float = 1750.0            # кг/м³
    burn_a: float = 4.0e-5             # r = a·p^n, м/с, p в Па (при T_ref)
    burn_n: float = 0.35
    temp_sensitivity: float = 0.002    # σp, 1/K — чувствительность скорости горения к температуре
    T_ref_C: float = 20.0
    c_star: float = 1500.0             # характеристическая скорость, м/с
    gamma: float = 1.2                 # показатель адиабаты продуктов сгорания


@dataclass
class Grain:
    """Заряд: канальные шашки (BATES), бронированная наружная поверхность."""
    outer_diameter_m: float = 0.11
    inner_diameter_m: float = 0.08
    segment_length_m: float = 0.145
    segments: int = 3
    ends_burning: bool = True          # горят торцы шашек


@dataclass
class Nozzle:
    throat_diameter_m: float = 0.0235
    expansion_ratio: float = 6.0
    efficiency: float = 0.95           # потери в сопле (CF·η)


@dataclass
class Motor:
    """Пороховой ракетный двигатель (ускоритель).

    mode: simple — средняя тяга и время работы с профилем; table — таблица [[t, F], …];
    grain — расчёт внутренней баллистики (заряд + топливо + сопло).
    """
    mode: str = "simple"
    count: int = 1
    thrust_N: float = 5000.0           # simple: средняя тяга одного двигателя
    burn_s: float = 1.2
    profile: str = "flat"              # flat | progressive | regressive
    table: list = field(default_factory=list)
    propellant: Propellant = field(default_factory=Propellant)
    grain: Grain = field(default_factory=Grain)
    nozzle: Nozzle = field(default_factory=Nozzle)
    igniter_pressure_MPa: float = 1.5  # давление в камере после срабатывания воспламенителя (grain)
    free_volume_l: float = 0.1         # свободный объём камеры кроме канала (grain)
    # прочность корпуса двигателя (0 — не проверять)
    case_outer_diameter_m: float = 0.0
    case_wall_m: float = 0.0
    case_sigma_b_MPa: float = 0.0      # предел прочности материала корпуса
    case_safety_factor: float = 1.5    # требуемый коэффициент безопасности по давлению
    isp_s: float = 220.0               # simple/table: для массы топлива
    propellant_mass_kg: float = 0.0    # simple/table: 0 — по Isp
    case_mass_kg: float = 3.5          # корпус с соплом и узлами (сбрасывается)
    case_mass_max_pressure_MPa: float = 12.0   # допустимое давление в камере (МЕОР)
    ignition_delay_s: float = 0.03     # нарастание тяги
    angle_deg: float = 12.0            # наклон оси двигателя к оси самолёта (+ — вверх)
    offset_m: float = 0.0              # расстояние линии тяги от ЦМ (+ — кабрирующий момент)
    misalignment_deg: float = 0.0      # перекос вектора тяги (технологический)
    x_from_cg_m: float = -0.3          # положение ускорителя по оси от ЦМ (для смещения ЦМ)
    z_from_cg_m: float = -0.064        # положение оси ускорителя по высоте от ЦМ (− — ниже)
    y_spacing_m: float = 0.0           # расстояние между ускорителями по размаху (2 шт. — ±y/2)
    misalignment_lat_deg: float = 0.0  # боковой перекос вектора тяги
    separation_speed_ms: float = 1.0   # скорость отталкивания корпуса при сбросе (вниз)
    nozzle_exit_diameter_m: float = 0.0   # 0 — по сопловому блоку (grain) или 0.6·диаметра корпуса
    jettison_delay_s: float = 0.3
    case_cd: float = 0.9
    case_diameter_m: float = 0.12
    case_length_m: float = 0.6


@dataclass
class Environment:
    altitude_m: float = 0.0
    temperature_C: float = 15.0
    headwind_ms: float = 0.0           # + — встречный
    crosswind_ms: float = 0.0          # боковой ветер (+ — слева направо)
    air_temperature_C: float | None = None   # температура воздуха (None — по МСА)


@dataclass
class Control:
    autopilot: bool = True
    pitch_hold_deg: float = 0.0        # 0 — угол установки на ПУ
    k_theta: float = 1.6               # δв = kθ·Δθ + kq·q
    k_q: float = 0.35
    alpha_limiter: bool = True         # ограничение угла атаки (α_доп = α_св − 2°)
    engage_delay_s: float = 0.0        # задержка включения автопилота после схода
    k_phi: float = 1.0                 # элероны: δэ = −(kφ·φ + kp·p)
    k_p: float = 0.15
    k_r: float = 0.6                   # руль направления: δн = kr·r + kψ·ψ
    k_psi: float = 0.5


@dataclass
class Requirements:
    min_speed_factor: float = 1.1      # V к выгоранию ≥ k·VS
    n_x_max: float = 15.0              # допустимая продольная перегрузка
    min_height_m: float = 0.5          # минимальная высота над землёй после схода
    max_theta_dev_deg: float = 15.0
    alpha_margin_deg: float = 2.0      # запас до угла сваливания
    min_success_probability: float = 0.99
    max_bank_deg: float = 30.0
    max_sideslip_deg: float = 15.0
    design_crosswind_ms: float = 7.0  # расчётный боковой ветер
    min_tail_clearance_m: float = 0.1  # мин. зазор струи / корпуса до оперения
    jet_safe_speed_ms: float = 20.0    # граница опасной зоны струи (скорость на оси)
    min_prop_clearance_m: float = 0.05 # зазор винта до направляющей, земли, струи, корпуса


@dataclass
class Dispersion:
    """Среднеквадратические отклонения (1σ) для статистических испытаний."""
    runs: int = 300                    # ≥ 300 без отказов подтверждает P ≥ 0.99 с дов. 95 %
    seed: int = 1
    thrust_pct: float = 3.0
    burn_time_pct: float = 2.0
    misalignment_deg: float = 0.25
    offset_m: float = 0.004
    mass_pct: float = 1.5
    Cm_alpha_pct: float = 10.0
    headwind_ms: float = 3.0
    temperature_C: float = 15.0        # σ температуры заряда
    crosswind_ms: float = 3.0
    imbalance_pct: float = 2.0         # разнотяг ускорителей (σ)


@dataclass
class PyroConfig:
    name: str = "Пиротехнический старт"
    description: str = ""
    aircraft_file: str = ""            # полная модель AeroCalc (заменяет блок aircraft)
    aircraft: AircraftData = field(default_factory=AircraftData)
    engine: Engine = field(default_factory=Engine)
    launcher: Launcher = field(default_factory=Launcher)
    motor: Motor = field(default_factory=Motor)
    environment: Environment = field(default_factory=Environment)
    control: Control = field(default_factory=Control)
    requirements: Requirements = field(default_factory=Requirements)
    dispersion: Dispersion = field(default_factory=Dispersion)
    temperatures_C: list = field(default_factory=lambda: [-40.0, 15.0, 50.0])
    sites: list = field(default_factory=lambda: [[0.0, -40.0], [0.0, 45.0], [1500.0, 35.0], [3000.0, 25.0]])
    sim_time_s: float = 8.0
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "PyroConfig":
        return _build(cls, d, "pyro")

    @classmethod
    def load(cls, path) -> "PyroConfig":
        p = Path(path)
        cfg = cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        if cfg.aircraft_file:
            f = Path(cfg.aircraft_file)
            if not f.is_absolute():
                f = p.resolve().parent / f
            cfg.aircraft = aircraft_data_from_model(f)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> list[str]:
        err, warn = [], []
        a, ln, m = self.aircraft, self.launcher, self.motor
        for nm, v in [("aircraft.mass_kg", a.mass_kg), ("aircraft.wing_area_m2", a.wing_area_m2),
                      ("aircraft.mac_m", a.mac_m), ("aircraft.CL_alpha", a.CL_alpha), ("aircraft.CLmax", a.CLmax),
                      ("motor.count", m.count)]:
            if not v > 0:
                err.append(f"{nm} должно быть > 0")
        if a.Cm_alpha >= 0:
            warn.append("Cm_alpha ≥ 0 — самолёт статически неустойчив, старт без автопилота невозможен")
        if a.Cm_de >= 0:
            err.append("aircraft.Cm_de должно быть < 0 (отклонение руля вниз — пикирующий момент)")
        if ln.rail_length_m < 0 or not 0 <= ln.angle_deg < 80:
            err.append("launcher: длина ≥ 0, угол 0…80°")
        if ln.rail_length_m > 0 and ln.shoe_front_m <= ln.shoe_rear_m:
            err.append("launcher.shoe_front_m должно быть больше shoe_rear_m")
        if m.mode not in ("simple", "table", "grain"):
            err.append("motor.mode: simple | table | grain")
        if m.mode == "simple" and (m.thrust_N <= 0 or m.burn_s <= 0):
            err.append("motor.thrust_N и motor.burn_s должны быть > 0")
        if m.mode == "table":
            t = m.table
            if len(t) < 2 or any(len(r) != 2 for r in t) or any(t[i + 1][0] <= t[i][0] for i in range(len(t) - 1)):
                err.append("motor.table: не менее двух строк [t, F] с возрастающим t")
        if m.mode == "grain":
            g, nz = m.grain, m.nozzle
            if not 0 < g.inner_diameter_m < g.outer_diameter_m:
                err.append("motor.grain: 0 < inner_diameter_m < outer_diameter_m")
            if g.segments < 1 or g.segment_length_m <= 0:
                err.append("motor.grain: segments ≥ 1, segment_length_m > 0")
            if nz.throat_diameter_m <= 0 or nz.expansion_ratio < 1:
                err.append("motor.nozzle: throat_diameter_m > 0, expansion_ratio ≥ 1")
            if not 0 < m.propellant.burn_n < 1:
                err.append("motor.propellant.burn_n должен быть в (0, 1) — иначе горение неустойчиво")
        if m.profile not in ("flat", "progressive", "regressive"):
            err.append("motor.profile: flat | progressive | regressive")
        if m.count == 2 and m.y_spacing_m < 0:
            err.append("motor.y_spacing_m должно быть ≥ 0")
        for i, site in enumerate(self.sites):
            if not (isinstance(site, list) and len(site) == 2):
                err.append(f"sites[{i}]: ожидается [высота, м; температура воздуха, °C]")
        e = self.engine
        if e.type not in ("linear", "piston"):
            err.append("engine.type: linear | piston")
        if e.placement not in ("tractor", "pusher"):
            err.append("engine.placement: tractor | pusher")
        if e.rotation not in ("right", "left"):
            err.append("engine.rotation: right | left")
        if e.type == "piston" and not (e.power_kW > 0 and e.rpm > 0 and e.prop_diameter_m > 0
                                       and 0 < e.figure_of_merit <= 1 and 0 < e.prop_efficiency <= 1):
            err.append("engine: power_kW, rpm, prop_diameter_m > 0; КПД и качество винта в (0, 1]")
        if e.type == "piston" and e.x_m != 0 and (e.x_m > 0) != (e.placement == "tractor"):
            warn.append(f"engine.x_m = {e.x_m} не соответствует размещению {e.placement}")
        ga = math.radians(m.angle_deg)
        geo = m.x_from_cg_m * math.sin(ga) - m.z_from_cg_m * math.cos(ga)
        if abs(geo - m.offset_m) > 0.01 and (m.x_from_cg_m or m.z_from_cg_m):
            need = math.degrees(math.atan2(m.z_from_cg_m, m.x_from_cg_m)) % 180 if m.x_from_cg_m else 90.0
            warn.append(f"Линия тяги ускорителя по его положению (x = {m.x_from_cg_m:+.2f}, z = {m.z_from_cg_m:+.2f} м, "
                        f"наклон {m.angle_deg:.0f}°) проходит в {1000 * geo:+.0f} мм от ЦМ, а motor.offset_m = "
                        f"{1000 * m.offset_m:+.0f} мм; через ЦМ — при наклоне ≈ {need:.0f}°")
        if abs(m.angle_deg) > 45:
            warn.append(f"Большой наклон оси ускорителя {m.angle_deg}° — потеря продольной тяги")
        if err:
            raise ValueError("; ".join(err))
        return warn


def aircraft_data_from_model(path) -> AircraftData:
    """Характеристики самолёта для старта по полной модели AeroCalc (взлётная конфигурация)."""
    from ..aerodynamics import Aerodynamics
    from ..dynamics import FlightDynamics, inertia
    from ..model import Aircraft
    from ..performance import Performance
    from ..stability import static_stability
    from ..atmosphere import isa
    ac = Aircraft.load(path) if not isinstance(path, Aircraft) else path
    aero = Aerodynamics(ac)
    perf = Performance(ac, aero)
    stab = static_stability(ac, aero)
    lc = ac.launch
    m = lc.launch_mass_kg if lc.launch_mass_kg > 0 else ac.mass.mtow
    h = ac.operations.field_elevation_m
    vs = perf.v_stall(m, h, "takeoff")
    M = max(1.1 * vs / isa(h).a, 0.05)
    d = FlightDynamics(ac, aero, stab).derivatives(h, M, m, "takeoff")
    t0, t1 = perf.thrust(0.0, h), perf.thrust(40.0, h)
    return AircraftData(
        name=ac.name, mass_kg=m, Iyy_kgm2=inertia(ac, m)[1], length_m=ac.fuselage.length,
        wing_area_m2=ac.wing.area, mac_m=aero.pf.mac, wing_incidence_deg=ac.wing.incidence_deg,
        CL_alpha=aero.cl_alpha(M), alpha0_deg=math.degrees(aero.alpha0["takeoff"]),
        CLmax=aero.clmax("takeoff"), alpha_stall_deg=math.degrees(aero.alpha_stall("takeoff", M)),
        CD0=aero.cd0(M, h, "takeoff"), k_induced=aero.k_factor("takeoff", mach=M),
        Cm_alpha=d["CMa"], Cm_q=d["CMq"], Cm_de=d["CMde"], CL_de=d["CLde"],
        elevator_max_deg=min(lc.elevator_max_deg, ac.controls.max_elevator_deg),
        engine_on=lc.engine_on, engine_thrust_static_N=t0, engine_thrust_slope_Ns_m=(t1 - t0) / 40.0,
        engine_offset_m=lc.engine_offset_m,
        span_m=ac.wing.span, Ixx_kgm2=inertia(ac, m)[0], Izz_kgm2=inertia(ac, m)[2],
        CY_beta=d["CYb"], Cl_beta=d["Clb"], Cn_beta=d["Cnb"], Cl_p=d["Clp"], Cn_p=d["Cnp"], Cl_r=d["Clr"],
        Cn_r=d["Cnr"], Cl_da=d["Clda"], Cn_da=d["Cnda"], CY_dr=d["CYdr"], Cn_dr=d["Cndr"], Cl_dr=d["Cldr"],
        aileron_max_deg=ac.controls.max_aileron_deg, rudder_max_deg=ac.controls.max_rudder_deg,
        tail_x_m=-ac.htail.arm + (aero.pf.x_ac - (aero.pf.x_le_mac + ac.mass.cg_aft * aero.pf.mac)),
        tail_z_m=_tail_z(ac), tail_chord_m=math.sqrt(ac.htail.area / max(ac.htail.aspect_ratio, 0.5)))


def _tail_z(ac) -> float:
    f = ac.fuselage
    if f.tail_type == "T":
        return 0.15 * f.diameter + math.sqrt(ac.vtail.area * ac.vtail.aspect_ratio)
    if f.tail_type == "twin_boom":
        return ac.tail_booms.z_offset_m
    return 0.15 * f.diameter


def config_from_aircraft(path) -> PyroConfig:
    """Полный файл старта, заполненный по модели самолёта (файл или Aircraft) и её блоку launch."""
    from ..aerodynamics import Aerodynamics
    from ..model import Aircraft
    from ..stability import prop_x_from_nose
    ac = path if isinstance(path, Aircraft) else Aircraft.load(path)
    lc = ac.launch
    a = aircraft_data_from_model(ac)
    motor = Motor(mode="simple", count=lc.booster_count, thrust_N=lc.booster_thrust_N or 3 * a.mass_kg * 9.81,
                  burn_s=lc.booster_burn_s, profile=lc.thrust_profile, isp_s=lc.isp_s,
                  propellant_mass_kg=lc.propellant_mass_kg, case_mass_kg=lc.booster_case_mass_kg,
                  angle_deg=lc.booster_angle_deg, offset_m=lc.thrust_line_offset_m,
                  jettison_delay_s=lc.jettison_delay_s, x_from_cg_m=lc.booster_x_m)
    ga = math.radians(motor.angle_deg)
    motor.z_from_cg_m = (motor.x_from_cg_m * math.sin(ga) - motor.offset_m) / math.cos(ga)
    pr = ac.propulsion
    eng = Engine()
    if pr.type == "propeller":
        pf = Aerodynamics(ac).pf
        x_cg = pf.x_le_mac + ac.mass.cg_aft * pf.mac
        eng = Engine(type="piston", placement=pr.placement, power_kW=pr.power_kW * pr.engines,
                     rpm=pr.prop_rpm / math.sqrt(pr.engines), prop_diameter_m=pr.prop_diameter * math.sqrt(pr.engines),
                     prop_efficiency=pr.prop_efficiency, figure_of_merit=pr.figure_of_merit,
                     prop_blades=pr.prop_blades, prop_chord_ratio=pr.prop_chord_ratio, prop_cd0=pr.prop_cd0,
                     rotation=pr.prop_rotation, supercharged=pr.supercharged,
                     critical_altitude_m=pr.critical_altitude_m,
                     x_m=(x_cg - prop_x_from_nose(ac)) or (-1e-3 if pr.placement == "pusher" else 1e-3),
                     z_m=pr.thrust_line_z_m)
    return PyroConfig(
        name=f"Пиростарт: {ac.name}", aircraft=a, engine=eng,
        launcher=Launcher(rail_length_m=lc.rail_length_m, angle_deg=lc.rail_angle_deg, height_m=lc.rail_height_m,
                          friction=lc.rail_friction, mount_incidence_deg=lc.mount_incidence_deg,
                          rail_z_m=lc.rail_z_m),
        motor=motor, environment=Environment(altitude_m=ac.operations.field_elevation_m),
        control=Control(autopilot=lc.autopilot, pitch_hold_deg=lc.pitch_hold_deg),
        requirements=Requirements(min_speed_factor=lc.min_speed_factor, n_x_max=lc.n_max_allow,
                                  design_crosswind_ms=lc.design_crosswind_ms),
        dispersion=Dispersion(runs=lc.monte_carlo_runs), sites=[list(x) for x in lc.sites],
        sim_time_s=lc.sim_time_s)
