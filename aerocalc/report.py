"""HTML-отчёт для заказчика (самодостаточный файл с встроенными графиками) и CSV-выгрузки."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

from . import plots

RU = {
    "VS1_clean": "VS1 — сваливание, крейсерская конфигурация", "VS_takeoff": "VS — взлётная конфигурация",
    "VS0_landing": "VS0 — посадочная конфигурация", "VSW_stall_warning": "Срабатывание сигнализации сваливания",
    "VR": "VR — подъём передней опоры", "VLOF": "VLOF — отрыв", "V2": "V2 — безопасная скорость взлёта",
    "VREF": "VREF — скорость захода на посадку", "VMD_min_drag": "Скорость минимального сопротивления",
    "VMP_min_power": "Скорость минимальной мощности", "VMO_VC": "VMO / VC", "VA_manoeuvre": "VA — манёвренная",
    "fuel": "Топливо", "maintenance": "ТО и ремонт", "engine_reserve": "Резерв на двигатели",
    "fees": "Аэропортовые/навигационные сборы", "crew": "Экипаж", "insurance": "Страхование",
    "hangar": "Ангар", "training": "Обучение", "management": "Управление", "depreciation": "Амортизация",
    "interest": "Проценты по кредиту", "wing": "Крыло", "htail": "ГО", "vtail": "ВО",
    "fuselage": "Фюзеляж", "nacelles": "Гондолы", "misc": "Прочее", "total": "Итого",
}

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:1000px;margin:0 auto;
padding:24px;color:#1d2330;line-height:1.45}
header{border-bottom:3px solid #2a6fdb;padding-bottom:12px;margin-bottom:20px}
h1{margin:0 0 4px;font-size:24px} h2{margin-top:34px;border-bottom:1px solid #dde3ec;padding-bottom:4px;
font-size:19px} h3{font-size:15px;margin-bottom:6px}
.meta{color:#5b6577;font-size:13px} table{border-collapse:collapse;width:100%;margin:8px 0 14px;
font-size:13px} th,td{border-bottom:1px solid #e6eaf0;padding:5px 8px;text-align:left}
th{background:#f4f6fa} td.n{text-align:right;font-variant-numeric:tabular-nums}
img{max-width:100%;margin:8px 0;border:1px solid #eef1f5;border-radius:4px}
.ok{color:#11803e;font-weight:600}.bad{color:#c62828;font-weight:600}
.warn{background:#fff6e0;border-left:4px solid #f0a500;padding:8px 12px;margin:8px 0;font-size:13px}
.kpi{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}
.kpi div{background:#f4f6fa;border-radius:6px;padding:10px}.kpi b{display:block;font-size:18px}
.kpi span{font-size:12px;color:#5b6577} footer{margin-top:40px;font-size:11px;color:#7a8394}
@media print{h2{page-break-before:auto} img{page-break-inside:avoid}}
"""


def _f(v, d=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        if abs(v) >= 1000:
            return f"{v:,.0f}".replace(",", " ")
        return f"{v:.{d}f}"
    return html.escape(str(v))


def _table(rows, headers=None):
    out = ["<table>"]
    if headers:
        out.append("<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr>")
    for r in rows:
        out.append("<tr>" + "".join(
            f"<td class='n'>{_f(c)}</td>" if isinstance(c, (int, float)) else f"<td>{_f(c)}</td>"
            for c in r) + "</tr>")
    out.append("</table>")
    return "".join(out)


def _img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plots.plt.close(fig)
    return f"<img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'/>"


def _figs(r, section):
    return "".join(_img(fn(r)) for sec, fn in plots.ALL if sec == section and sec in r)


def build_html(r: dict) -> str:
    m = r["meta"]
    s = []
    s.append(f"<header><h1>{html.escape(m['aircraft'])}</h1>"
             f"<div class='meta'>{html.escape(m.get('company', ''))} · Проект: {html.escape(m.get('project', ''))}"
             f" · Заказчик: {html.escape(m.get('client', ''))} · Ред. {html.escape(m.get('revision', ''))}"
             f" · Исполнитель: {html.escape(m.get('engineer', ''))} · {m['date']} · AeroCalc {m['version']}</div>"
             f"<p>{html.escape(m.get('description', ''))}</p></header>")
    for w in r.get("warnings", []):
        s.append(f"<div class='warn'>Исходные данные: {html.escape(w)}</div>")

    s.append("<h2>1. Сводка результатов</h2><div class='kpi'>")
    for k, v in r["summary"].items():
        cls = ""
        if isinstance(v, str) and "ДОРАБОТКА" in v:
            cls = " class='bad'"
        elif isinstance(v, str) and "ОБЕСПЕЧЕНА" in v:
            cls = " class='ok'"
        s.append(f"<div><b{cls}>{_f(v)}</b><span>{html.escape(k)}</span></div>")
    s.append("</div>")

    a = r["aero"]
    s.append("<h2>2. Аэродинамика</h2>")
    s.append(_table([
        ["Удлинение крыла", a["aspect_ratio"]], ["САХ, м", a["mac"]],
        ["Хорды корень / конец, м", f"{a['root_chord']:.3f} / {a['tip_chord']:.3f}"],
        ["Стреловидность по передней кромке, °", a["sweep_le_deg"]],
        ["Коэффициент Освальда e", a["oswald_e"]], ["Эффективность по размаху (VLM)", a["vlm_span_efficiency"]],
        ["CLα самолёта (DATCOM), 1/рад", a["cl_alpha_aircraft_per_rad"]],
        ["CLα крыла (VLM), 1/рад", a["cl_alpha_vlm_wing_per_rad"]],
        ["α0 крыла (VLM), °", a["alpha0_deg"]["clean"]],
        ["CD0 (крейсер)", f"{a['cd0_cruise']:.5f}"], ["Kmax", a["ld_max"]],
        ["M кризиса (CL=0.4)", a["mach_dd_at_cl_0.4"]],
    ], ["Параметр", "Значение"]))
    s.append("<h3>Разбивка CD0 по агрегатам (метод эквивалентной шероховатости, Raymer)</h3>")
    s.append(_table([[RU.get(k, k), f"{v:.5f}", f"{100 * v / a['cd0_breakdown']['total']:.1f} %"]
                     for k, v in a["cd0_breakdown"].items()], ["Агрегат", "ΔCD0", "Доля"]))
    if "airfoil" in r:
        pol = r["airfoil"]["polar"]
        s.append(f"<h3>2D CFD профиля NACA {r['airfoil']['code']} (Хесс–Смит)</h3>")
        s.append(f"<p>dcl/dα = {pol['cl_alpha_per_rad']:.3f} 1/рад, α0 = {pol['alpha0_deg']:.2f}°.</p>")
        s.append(_figs(r, "airfoil"))
    s.append(_figs(r, "aero"))

    if "performance" in r:
        p = r["performance"]
        s.append("<h2>3. Лётно-технические характеристики</h2><h3>Характерные скорости (EAS)</h3>")
        s.append(_table([[RU.get(k, k), v] for k, v in p["v_speeds_kt"].items()], ["Скорость", "kt"]))
        c = p["cruise"]
        s.append("<h3>Крейсерский режим</h3>")
        s.append(_table([["Высота, м", c["h_m"]], ["V истинная, kt", c["V_tas_kt"]], ["M", c["mach"]],
                         ["CL", c["CL"]], ["Качество", c["L_D"]], ["Потребная тяга, Н", c["drag_N"]],
                         ["Располагаемая тяга, Н", c["thrust_available_N"]],
                         ["Часовой расход, кг/ч", c["fuel_flow_kg_h"]],
                         ["Километровый расход, км/кг", c["specific_range_km_per_kg"]]], ["", ""]))
        to, ld = p["takeoff"], p["landing"]
        s.append("<h3>Взлёт и посадка</h3>")
        s.append(_table([
            ["Разбег, м", to["ground_roll_m"]], ["Воздушный участок до препятствия, м", to["air_distance_m"]],
            ["Взлётная дистанция ×1.15, м", to["field_length_m"]], ["Градиент набора, %", to["climb_gradient_pct"]],
            ["Посадочная дистанция, м", ld["landing_distance_m"]], ["Пробег, м", ld["braking_m"]],
            ["Потребная ВПП (÷0.6), м", ld["field_length_m"]], ["V захода, kt", ld["v_app_kt"]]], ["", ""]))
        s.append("<h3>Нагрузка — дальность</h3>")
        s.append(_table([[x["point"], x["payload_kg"], x["fuel_kg"], x["tow_kg"], x["range_km"], x["range_nm"]]
                         for x in p["payload_range"]],
                        ["Точка", "Нагрузка, кг", "Топливо, кг", "Взл. масса, кг", "Дальность, км", "nm"]))
        g = p["glide"]
        s.append(_table([["Продолжительность (наивыгодн.), ч", p["endurance"]["endurance_h"]],
                         ["Практический потолок, м", p["climb"]["ceiling_service_m"]],
                         ["Динамический потолок, м", p["climb"]["ceiling_absolute_m"]],
                         ["Макс. угл. скорость устан. виража у земли, °/с", p["turn"]["max_sustained_turn_rate_deg_s"]],
                         ["Качество планирования", g["best_glide_ratio"]],
                         ["Дальность планирования с крейс. высоты, км", g["distance_from_cruise_alt_km"]]], ["", ""]))
        s.append(_figs(r, "performance"))

    if "stall" in r:
        st = r["stall"]
        cs = st["critical_section"]
        s.append("<h2>4. Режимы сваливания</h2>")
        s.append(f"<p>Начало срыва: <b>{html.escape(cs['pattern'])}</b> (η = {cs['eta_onset']:.2f}, "
                 f"α = {cs['alpha_onset_deg']:.1f}°). Оценка: {html.escape(cs['verdict'])}. "
                 f"CLmax крыла по методу критического сечения {cs['CLmax_wing_vlm']:.3f}, "
                 f"эмпирически {cs['CLmax_wing_empirical']:.3f}.</p>")
        for w in st["warnings"]:
            s.append(f"<div class='warn'>{html.escape(w)}</div>")
        s.append("<h3>Скорости сваливания</h3>")
        s.append(_table([[plots.CFG_RU[x["config"]], x["weight"], x["mass_kg"], x["vs_eas_kt"],
                          x["vs_cruise_alt_tas_kt"]] for x in p["stall"]["table"]] if "performance" in r else [],
                        ["Конфигурация", "Масса", "кг", "VS EAS, kt", "VS TAS на H крейс., kt"]))
        if "performance" in r:
            s.append(_table([[b["bank_deg"], b["load_factor"], b["vs_kt"]] for b in p["stall"]["bank"]],
                            ["Крен, °", "n", "VS, kt"]))
        s.append(_table([[x["alpha_deg"], 100 * x["stalled_span_fraction"]] for x in st["progression"]],
                        ["α, °", "Сорвано, % размаха"]))
        s.append(_figs(r, "stall"))

    if "loads" in r:
        v = r["loads"]
        s.append("<h2>5. Нагрузки (диаграмма V-n)</h2>")
        s.append(_table([[k, val] for k, val in v["speeds_kt"].items()] +
                        [["n+ манёвр", v["n_limit_pos"]], ["n− манёвр", v["n_limit_neg"]],
                         ["n порыв при VC", v["n_gust_VC"]], ["n порыв при VD", v["n_gust_VD"]],
                         ["n расчётная эксплуатационная", v["n_design_limit"]],
                         ["n разрушающая", v["n_ultimate"]]], ["Параметр", "Значение (kt EAS / n)"]))
        s.append(_figs(r, "loads"))

    if "structures" in r:
        st = r["structures"]
        cls = "ok" if "ОБЕСПЕЧЕНА" in st["status"] else "bad"
        s.append("<h2>6. Прочность крыла (МКЭ)</h2>")
        s.append(f"<p>Балочная МКЭ-модель кессона: {st['n_elements']} элементов, {st['n_dof']} степеней свободы, "
                 f"материал {html.escape(st['material'])}. Итог: <span class='{cls}'>{st['status']}</span>. "
                 f"Расчётный случай: {html.escape(st['critical_case'])}.</p>")
        s.append(_table([[c["name"], c["root_bending_Nm"], c["root_shear_N"], c["root_torque_Nm"],
                          c["tip_deflection_m"], c["max_von_mises_MPa"], c["min_ms_ultimate"],
                          c["min_ms_buckling"]] for c in st["cases"]],
                        ["Случай", "M корн., Н·м", "Q корн., Н", "Mкр, Н·м", "Прогиб, м", "σ_экв max, МПа",
                         "MS разр.", "MS устойч."]))
        s.append(_table([[f"{i + 1}", m_["type"], m_["freq_hz"]] for i, m_ in enumerate(st["modes"])],
                        ["Тон", "Тип", "Частота, Гц"]))
        dv = "ok" if st["divergence_ok"] else "bad"
        s.append(f"<p>Скорость дивергенции (EAS): {_f(st['divergence_speed_eas_kt'], 0)} kt, требуется ≥ "
                 f"{_f(st['divergence_required_kt'], 0)} kt — <span class='{dv}'>"
                 f"{'выполнено' if st['divergence_ok'] else 'НЕ выполнено'}</span>. "
                 f"Отношение частот кручение/изгиб {_f(st['freq_ratio_torsion_bending'])} "
                 f"(желательно > 2 для удаления от флаттера; окончательно — флаттерный расчёт).</p>")
        s.append(_figs(r, "structures"))

    if "stability" in r:
        sb = r["stability"]
        s.append("<h2>7. Продольная устойчивость</h2>")
        s.append(_table([["Фокус самолёта, % САХ", 100 * sb["neutral_point_mac"]],
                         ["Фокус, м от носа", sb["x_neutral_point_m"]],
                         ["Запас устойчивости, передняя центровка, % САХ", 100 * sb["static_margin_fwd"]],
                         ["Запас устойчивости, задняя центровка, % САХ", 100 * sb["static_margin_aft"]],
                         ["dε/dα", sb["downwash_gradient"]], ["V_ГО", sb["VH"]], ["V_ВО", sb["VV"]],
                         ["Cmα (задняя центровка), 1/рад", sb["cm_alpha_aft_cg"]]], ["Параметр", "Значение"]))
        for n_ in sb["notes"]:
            s.append(f"<div class='warn'>{html.escape(n_)}</div>")

    if "economics" in r:
        e = r["economics"]
        cur = e["currency"]
        s.append("<h2>8. Экономика и бизнес-модель</h2>")
        s.append(_table([[RU.get(k, k), v] for k, v in e["variable_per_hour"].items()] +
                        [["Переменные, за час", e["variable_cost_per_hour"]]],
                        ["Переменные расходы", f"{cur}/ч"]))
        s.append(_table([[RU.get(k, k), v] for k, v in e["fixed_per_year"].items()] +
                        [["Постоянные, за год", e["fixed_cost_per_year"]]], ["Постоянные расходы", f"{cur}/год"]))
        ch, op, ow = e["charter"], e["operator"], e["owner"]
        s.append(_table([
            ["Полная стоимость лётного часа", e["total_cost_per_hour"]],
            ["Себестоимость кресло-км", e["cost_per_seat_km"]],
            ["Годовые расходы", e["annual_cost"]],
            ["Владелец: доход от чартера в год", ch["revenue"]],
            ["Владелец: чистая стоимость своего лётного часа", ow["net_cost_per_owner_hour"]],
            ["Владелец + чартер: NPV", ch["npv"]],
            ["Оператор (весь налёт — чартер): NPV", op["npv"]],
            ["Оператор: IRR, %", None if op["irr"] is None else 100 * op["irr"]],
            ["Оператор: ставка чартера для NPV = 0", op["required_rate_for_npv0"]],
            ["Безубыточный чартерный налёт, ч/год", ch["breakeven_charter_hours"]],
        ], ["Показатель", cur]))
        s.append(f"<p>Вывод: {html.escape(ch['verdict'])}.</p>")
        s.append(_figs(r, "economics"))

    s.append("<footer>Расчёт выполнен инженерными методами предварительного проектирования (ISA, панельный "
             "метод Хесса–Смита, метод дискретных вихрей, методики DATCOM/Raymer/Torenbeek, балочная МКЭ, "
             "CS-23/CS-25). Результаты предназначены для концептуальной и предэскизной стадий и не заменяют "
             "сертификационных расчётов, CFD/FEM высокого порядка (входные файлы ANSYS формируются командой "
             "<code>aerocalc ansys</code>) и лётных испытаний. "
             f"Время расчёта {m.get('runtime_s', 0):.2f} с.</footer>")
    return ("<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>"
            f"<title>{html.escape(m['aircraft'])} — отчёт AeroCalc</title><style>{CSS}</style></head><body>"
            + "".join(s) + "</body></html>")


def write_report(r: dict, path: str | Path) -> str:
    Path(path).write_text(build_html(r), encoding="utf-8")
    return str(path)


def write_csv_tables(r: dict, outdir: str | Path) -> list[str]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    files = []

    def dump(name, rows):
        if not rows:
            return
        keys = list(rows[0].keys())
        p = out / name
        p.write_text("\n".join([",".join(keys)] + [",".join(str(x.get(k, "")) for k in keys) for x in rows]) + "\n",
                     encoding="utf-8")
        files.append(str(p))

    if "performance" in r:
        dump("envelope.csv", r["performance"]["envelope"])
        dump("climb.csv", r["performance"]["climb"]["profile"])
        dump("payload_range.csv", r["performance"]["payload_range"])
        dump("stall_speeds.csv", r["performance"]["stall"]["table"])
    if "structures" in r:
        for i, c in enumerate(r["structures"]["cases"]):
            keys = ["y_m", "deflection_m", "twist_deg", "shear_N", "bending_Nm", "torque_Nm",
                    "von_mises_MPa", "ms_ultimate", "ms_buckling"]
            dump(f"wing_case{i + 1}.csv", [{k: c[k][j] for k in keys} for j in range(len(c["y_m"]))])
    return files
