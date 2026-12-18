"""Бизнес-модуль: стоимость лётного часа (прямые/постоянные расходы), себестоимость
кресло-км, финансирование, чартерная выручка, NPV/IRR, точка безубыточности,
чувствительность к налёту и цене топлива."""
from __future__ import annotations

from .model import Aircraft
from .units import NM


def _npv(rate, flows):
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(flows))


def _irr(flows):
    lo, hi = -0.99, 1.0
    f_lo, f_hi = _npv(lo, flows), _npv(hi, flows)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = _npv(mid, flows)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def annuity(principal, rate, years):
    if rate == 0:
        return principal / years
    return principal * rate / (1 - (1 + rate) ** -years)


def operating_economics(ac: Aircraft, perf_result: dict) -> dict:
    e = ac.economics
    cr = perf_result["cruise"]
    block_factor = 1.12                       # руление, набор, снижение
    fuel_kg_h = cr["fuel_flow_kg_h"] * block_factor
    block_speed_kmh = cr["V_tas_kt"] * NM / 1e3 * 0.88
    hours = e.annual_flight_hours
    flights = hours / max(e.average_stage_hours, 0.1)
    n_eng = ac.propulsion.engines

    variable = {
        "fuel": fuel_kg_h * e.fuel_price_per_kg,
        "maintenance": e.maintenance_per_fh,
        "engine_reserve": e.engine_reserve_per_fh * n_eng,
        "fees": e.fees_per_flight / max(e.average_stage_hours, 0.1),
    }
    var_h = sum(variable.values())
    loan = e.aircraft_price * e.loan_fraction
    depreciation = e.aircraft_price * (1 - e.residual_value_fraction) / e.ownership_years
    interest_avg = loan * e.interest_rate * 0.55      # средний остаток долга
    fixed = {
        "crew": e.crew_cost_per_year,
        "insurance": e.aircraft_price * e.insurance_rate,
        "hangar": e.hangar_per_year,
        "training": e.training_per_year,
        "management": e.management_per_year,
        "depreciation": depreciation,
        "interest": interest_avg,
    }
    fixed_y = sum(fixed.values())
    total_h = var_h + fixed_y / hours
    seats = max(ac.mass.seats, 1)
    km_y = hours * block_speed_kmh
    annual_cost = var_h * hours + fixed_y

    # чартер: собственник сдаёт часть налёта
    ch_hours = hours * e.charter_hours_fraction
    revenue = ch_hours * e.charter_rate_per_hour
    cash_fixed = fixed_y - depreciation - interest_avg   # без неденежных статей
    debt_service = annuity(loan, e.interest_rate, e.ownership_years)
    yearly_cf = revenue - var_h * hours - cash_fixed - debt_service
    flows = [-(e.aircraft_price - loan)] + [yearly_cf] * e.ownership_years
    flows[-1] += e.aircraft_price * e.residual_value_fraction
    npv = _npv(e.discount_rate, flows)
    irr = _irr(flows)
    margin_h = e.charter_rate_per_hour - var_h
    breakeven_h = (cash_fixed + debt_service) / margin_h if margin_h > 0 else None

    # сценарий владельца: чартер компенсирует часть затрат
    owner_hours = max(hours - ch_hours, 1e-9)
    owner_net = (annual_cost - revenue) / owner_hours if hours > ch_hours else None

    # сценарий чартерного оператора: весь налёт продаётся
    def op_flows(rate, H):
        cf = H * (rate - var_h) - cash_fixed - debt_service
        fl = [-(e.aircraft_price - loan)] + [cf] * e.ownership_years
        fl[-1] += e.aircraft_price * e.residual_value_fraction
        return fl
    op_fl = op_flows(e.charter_rate_per_hour, hours)
    n0 = _npv(e.discount_rate, op_flows(0.0, hours))
    n1 = _npv(e.discount_rate, op_flows(1.0, hours))
    req_rate = -n0 / (n1 - n0) if n1 != n0 else None
    operator = {"hours": hours, "revenue": hours * e.charter_rate_per_hour,
                "yearly_cash_flow": op_fl[1], "npv": _npv(e.discount_rate, op_fl),
                "irr": _irr(op_fl), "cash_flows": op_fl,
                "required_rate_for_npv0": req_rate}

    sens_hours = []
    for hh in [0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]:
        H = hours * hh
        sens_hours.append({"annual_hours": H, "cost_per_hour": var_h + fixed_y / H})
    sens_fuel = []
    for k in [0.7, 0.85, 1.0, 1.15, 1.3, 1.5]:
        sens_fuel.append({"fuel_price": e.fuel_price_per_kg * k,
                          "cost_per_hour": total_h + fuel_kg_h * e.fuel_price_per_kg * (k - 1)})
    return {
        "currency": e.currency,
        "block_fuel_kg_h": fuel_kg_h, "block_speed_kmh": block_speed_kmh,
        "flights_per_year": flights,
        "variable_per_hour": variable, "variable_cost_per_hour": var_h,
        "fixed_per_year": fixed, "fixed_cost_per_year": fixed_y,
        "total_cost_per_hour": total_h, "annual_cost": annual_cost,
        "cost_per_km": annual_cost / km_y,
        "cost_per_seat_km": annual_cost / (km_y * seats * e.load_factor),
        "cost_per_nm": annual_cost / km_y * 1.852,
        "charter": {
            "hours": ch_hours, "revenue": revenue, "yearly_cash_flow": yearly_cf,
            "debt_service": debt_service, "npv": npv, "irr": irr,
            "breakeven_charter_hours": breakeven_h,
            "cash_flows": flows,
            "verdict": ("владение с частичным чартером окупается" if npv > 0 else
                        "владение — центр затрат; чартер компенсирует часть расходов"),
        },
        "owner": {"owner_hours": owner_hours, "charter_offset": revenue,
                  "net_cost_per_owner_hour": owner_net,
                  "net_annual_cost": annual_cost - revenue},
        "operator": operator,
        "sensitivity_hours": sens_hours, "sensitivity_fuel": sens_fuel,
    }
