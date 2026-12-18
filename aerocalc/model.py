"""Модель исходных данных самолёта: загрузка/проверка JSON-проекта."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints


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
    airfoil: str = "2412"              # NACA 4-digit для панельного метода / VLM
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
    tail_type: str = "conventional"    # conventional | T


@dataclass
class Nacelles:
    count: int = 0
    length: float = 0.0
    diameter: float = 0.0


@dataclass
class Propulsion:
    type: str = "propeller"            # turbofan | propeller
    engines: int = 1
    thrust_static_N: float = 0.0       # на двигатель (ТРДД)
    tsfc_per_hour: float = 0.65        # 1/ч, крейсерский удельный расход (ТРДД)
    lapse_exponent: float = 0.75       # T ~ sigma^n
    mach_lapse: float = 0.25           # T ~ (1 - k·M)
    power_kW: float = 120.0            # на двигатель (винтовой)
    prop_efficiency: float = 0.80
    prop_diameter: float = 1.9
    bsfc_kg_per_kWh: float = 0.28
    reverse_thrust_fraction: float = 0.0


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
    certification: str = "CS-23"       # CS-23 | CS-25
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
    safety_factor: float = 1.5
    n_elements: int = 30


@dataclass
class Economics:
    currency: str = "USD"
    fuel_price_per_kg: float = 2.2
    aircraft_price: float = 450000.0
    residual_value_fraction: float = 0.5
    ownership_years: int = 10
    annual_flight_hours: float = 300.0
    average_stage_hours: float = 1.5
    crew_cost_per_year: float = 0.0
    maintenance_per_fh: float = 60.0
    engine_reserve_per_fh: float = 25.0     # на двигатель
    fees_per_flight: float = 40.0
    insurance_rate: float = 0.015           # доля стоимости в год
    hangar_per_year: float = 6000.0
    training_per_year: float = 2000.0
    management_per_year: float = 0.0
    loan_fraction: float = 0.6
    interest_rate: float = 0.07
    discount_rate: float = 0.08
    charter_rate_per_hour: float = 350.0
    charter_hours_fraction: float = 0.5
    load_factor: float = 0.6


@dataclass
class Meta:
    company: str = "AeroCalc Engineering"
    client: str = ""
    project: str = ""
    engineer: str = ""
    revision: str = "A"
    notes: str = ""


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
    economics: Economics = field(default_factory=Economics)
    meta: Meta = field(default_factory=Meta)

    # --- сериализация -------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict) -> "Aircraft":
        return _build(cls, data, "aircraft")

    @classmethod
    def load(cls, path: str | Path) -> "Aircraft":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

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
        for name, val in [("wing.area", w.area), ("wing.span", w.span), ("mass.mtow", m.mtow),
                          ("mass.oew", m.oew), ("fuselage.length", self.fuselage.length)]:
            if not val > 0:
                err.append(f"{name} должно быть > 0")
        if not 0.05 <= w.taper <= 1.0:
            err.append("wing.taper должно быть в диапазоне 0.05…1")
        if p.type not in ("turbofan", "propeller"):
            err.append("propulsion.type: turbofan | propeller")
        if p.type == "turbofan" and p.thrust_static_N <= 0:
            err.append("propulsion.thrust_static_N должно быть > 0 для ТРДД")
        if p.type == "propeller" and p.power_kW <= 0:
            err.append("propulsion.power_kW должно быть > 0 для винтового самолёта")
        if self.operations.certification not in ("CS-23", "CS-25"):
            err.append("operations.certification: CS-23 | CS-25")
        if err:
            raise ValueError("; ".join(err))
        if m.mlw > m.mtow:
            warn.append("MLW больше MTOW")
        if m.oew + m.max_payload + m.max_fuel < m.mtow:
            warn.append("OEW + max payload + max fuel < MTOW: MTOW недостижим")
        if m.oew + m.max_payload > m.mtow:
            warn.append("OEW + max payload > MTOW")
        ar = w.span ** 2 / w.area
        if not 4 <= ar <= 15:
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
