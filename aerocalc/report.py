"""HTML-отчёт для заказчика (самодостаточный файл с встроенными графиками) и CSV-выгрузки."""
from __future__ import annotations

import base64
import html
import io
import re
from pathlib import Path

from . import plots

RU = {
    "VS1_clean": "VS1 — сваливание, крейсерская конфигурация", "VS_takeoff": "VS — взлётная конфигурация",
    "VS0_landing": "VS0 — посадочная конфигурация", "VSW_stall_warning": "Срабатывание сигнализации сваливания",
    "VR": "VR — подъём передней опоры", "VLOF": "VLOF — отрыв", "V2": "V2 — безопасная скорость взлёта",
    "VREF": "VREF — скорость захода на посадку", "VMD_min_drag": "Скорость минимального сопротивления",
    "VMP_min_power": "Скорость минимальной мощности", "VMO_VC": "VMO / VC", "VA_manoeuvre": "VA — манёвренная",
    "wing": "Крыло", "htail": "ГО", "vtail": "ВО",
    "fuselage": "Фюзеляж", "nacelles": "Гондолы", "misc": "Прочее", "total": "Итого",
    "main_gear": "Основные опоры шасси", "nose_gear": "Передняя опора", "engine_installed": "Двигатели (с установкой)",
    "fuel_system": "Топливная система", "flight_controls": "Система управления", "instruments": "Приборы",
    "hydraulics": "Гидросистема", "electrical": "Электросистема", "avionics": "Авионика / БРЭО",
    "furnishings": "Оборудование кабины", "air_conditioning": "СКВ и ПОС", "apu": "ВСУ",
    "short_period": "Короткопериодическое", "phugoid": "Фугоидное", "dutch_roll": "Голландский шаг",
    "roll": "Крен (апериодическое)", "spiral": "Спиральное",
    "tail_booms": "Хвостовые балки",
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


class Raw(str):
    """Готовый HTML (не экранируется в таблицах)."""


def _f(v, d=2):
    if isinstance(v, Raw):
        return str(v)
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
    s.extend(_sec_datasheet(r))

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
        af = r["airfoil"]
        pol = af["polar"]
        if "properties" in af:
            pr = af["properties"]
            s.append(f"<h3>Профиль крыла: {html.escape(af['name'])} ({html.escape(af['title'])})</h3>")
            s.append(_table([
                ["Толщина, % хорды / положение, % хорды", f"{100 * pr['thickness']:.2f} / {100 * pr['x_thickness']:.1f}"],
                ["Кривизна, % хорды / положение, % хорды", f"{100 * pr['camber']:.2f} / {100 * pr['x_camber']:.1f}"],
                ["Радиус носка, % хорды / толщина задней кромки, % хорды",
                 f"{100 * pr['le_radius']:.2f} / {100 * pr['te_thickness']:.2f}"],
            ], ["Геометрия", "Значение"]))
            s.append("<p>Вязкие поляры — NeuralFoil (нейросеть, обученная на расчётах XFOIL, как поляры "
                     "airfoiltools.com), Ncrit = 9, при числах Рейнольдса по САХ крыла.</p>")
            s.append(_table([[p_["label"], f"{p_['re']:.3g}", p_["cl_max"], p_["alpha_stall_deg"], p_["ld_max"],
                              p_["alpha_ld_max_deg"], f"{p_['cd_min']:.4f}", p_["alpha0_deg"], p_["cm0"]]
                             for p_ in af["viscous"]],
                            ["Режим", "Re", "Clmax", "αкрит, °", "(Cl/Cd)max", "α при (Cl/Cd)max, °", "Cd min",
                             "α0, °", "Cm0"]))
        s.append("<h3>2D панельный метод (Хесс–Смит, невязкий)</h3>")
        s.append(f"<p>dcl/dα = {pol['cl_alpha_per_rad']:.3f} 1/рад, α0 = {pol['alpha0_deg']:.2f}°.</p>")
        s.append(_figs(r, "airfoil"))
    s.append(_figs(r, "aero"))

    s.extend(_sec_flow(r))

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

    s.extend(_sec_propulsion(r))
    s.extend(_sec_prop_sizing(r))
    s.extend(_sec_maneuver(r))
    s.extend(_sec_design(r))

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

    s.extend(_sec_flutter(r))
    s.extend(_sec_fatigue(r))

    if "stability" in r:
        sb = r["stability"]
        s.append("<h2>7. Продольная устойчивость</h2>")
        s.append(_table([["Фокус самолёта, % САХ", 100 * sb["neutral_point_mac"]],
                         ["Фокус, м от носа", sb["x_neutral_point_m"]],
                         ["Запас устойчивости, передняя центровка, % САХ", 100 * sb["static_margin_fwd"]],
                         ["Запас устойчивости, задняя центровка, % САХ", 100 * sb["static_margin_aft"]],
                         ["dε/dα", sb["downwash_gradient"]], ["V_ГО", sb["VH"]], ["V_ВО", sb["VV"]],
                         ["Cmα (задняя центровка), 1/рад", sb["cm_alpha_aft_cg"]]], ["Параметр", "Значение"]))
        pw = sb.get("power")
        if pw:
            s.append(f"<h3>Влияние работающего винта ({'толкающий' if pw['placement'] == 'pusher' else 'тянущий'}, "
                     f"набор на 1.3·VS1 = {pw['V_ms']:.0f} м/с, тяга {pw['thrust_N']:.0f} Н, Tc = {pw['Tc']:.2f})</h3>")
            s.append(_table([
                ["Нормальная сила винта: сдвиг фокуса, % САХ", 100 * pw["dh_prop"]],
                ["Обдув ГО: доля / прирост q_ГО/q / сдвиг фокуса, % САХ",
                 f"{pw['slipstream_coverage']:.2f} / {pw['d_eta_tail']:+.2f} / {100 * pw['dh_slipstream']:+.1f}"],
                ["dε/dα с обдувом", pw["downwash_gradient_power_on"]],
                ["Линия тяги: Cm / сдвиг фокуса, % САХ", f"{pw['Cm_thrust']:+.4f} / {100 * pw['dh_thrust_line']:+.1f}"],
                ["Фокус на взлётной мощности, % САХ", 100 * pw["neutral_point_power_on_mac"]],
                ["Запас устойчивости на мощности: передняя / задняя центровка, % САХ",
                 f"{100 * pw['static_margin_fwd_power_on']:.1f} / {100 * pw['static_margin_aft_power_on']:.1f}"],
                ["Изменение балансировочного отклонения руля высоты от тяги, °", pw["elevator_trim_change_deg"]],
                ["Винт: ΔCnβ (путевая устойчивость), 1/рад", pw["dCn_beta_prop"]],
            ], ["Параметр", "Значение"]))
        for n_ in sb["notes"]:
            s.append(f"<div class='warn'>{html.escape(n_)}</div>")

    s.extend(_sec_tail(r))
    s.extend(_sec_ground(r))
    s.extend(_sec_dynamics(r))
    s.extend(_sec_wind(r))
    s.extend(_sec_launch(r))
    s.extend(_sec_pyro(r))

    s.append("<footer>Расчёт выполнен инженерными методами предварительного проектирования (ISA, панельный "
             "метод Хесса–Смита, метод дискретных вихрей, методики DATCOM/Raymer/Torenbeek/Mattingly, балочная МКЭ, V-g флаттер, "
             "Майнер/Пэрис, MIL-F-8785C, CS-23/CS-25/MIL-A-8861). Результаты предназначены для концептуальной и предэскизной стадий и не заменяют "
             "сертификационных расчётов, CFD/FEM высокого порядка (входные файлы ANSYS формируются командой "
             "<code>aerocalc ansys</code>) и лётных испытаний. "
             f"Время расчёта {m.get('runtime_s', 0):.2f} с.</footer>")
    body = "".join(s)
    num = iter(range(1, 100))
    body = re.sub(r"<h2>(?:\d+\. )?", lambda _m: f"<h2>{next(num)}. ", body)
    return ("<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>"
            f"<title>{html.escape(m['aircraft'])} — отчёт AeroCalc</title><style>{CSS}</style></head><body>"
            + body + "</body></html>")


def _ok(flag, yes="выполнено", no="НЕ выполнено"):
    return Raw(f"<span class='ok'>{yes}</span>" if flag else f"<span class='bad'>{no}</span>")


def _lvl(v):
    if v is None:
        return "—"
    return {1: "1", 2: "2", 3: "3"}.get(v, "хуже 3")


def _sec_flow(r):
    if "flow" not in r:
        return []
    fl = r["flow"]
    s = ["<h2>Обтекание и распределение давления</h2>",
         f"<p>Метод: {html.escape(fl['method'])}. Режим: α = {fl['alpha_deg']:.1f}° (крейсерский), "
         f"M = {fl['mach']:.2f}; CL (крыло + ГО) = {fl['CL_lattice']:.3f}, в т. ч. ГО {fl['CL_htail']:.3f}. "
         "Интерактивная 3D-модель с линиями тока и картой Cp — файл <code>viewer.html</code> "
         "рядом с отчётом.</p>"]
    s.append(_table([[e["name"], e["kind"], e["area_m2"], e["cp_min"], e["cp_max"]] for e in fl["elements"]],
                    ["Элемент", "Тип", "Площадь поверхности, м²", "Cp min", "Cp max"]))
    sup = {k: v for k, v in fl.get("supersonic_fraction", {}).items() if v > 0.005}
    if sup:
        s.append("<div class='warn'>Местные сверхзвуковые зоны (Cp &lt; Cp* = "
                 f"{fl['cp_star']:.2f}): " + ", ".join(f"{html.escape(k)} — {100 * v:.0f} % поверхности"
                                                     for k, v in sup.items())
                 + ". Возможны скачки уплотнения; уточнение — RANS-расчёт (ANSYS Fluent).</div>")
    s.append(_figs(r, "flow"))
    return s


def _sec_propulsion(r):
    if "propulsion" not in r:
        return []
    pr = r["propulsion"]
    s = ["<h2>Силовая установка</h2>"]
    kind = {"afterburning": "ТРДДФ (форсажный, смешение потоков)", "turbofan": "ТРДД",
            "turboprop": "ТВД", "piston": "ПД", "propeller": "винтовая"}.get(pr["type"], pr["type"])
    s.append(f"<p>Тип: {kind}, двигателей: {pr['n_engines']}. Суммарная стартовая тяга (H = 0, M = 0): "
             f"{_f(pr['static_thrust_sl_N'] / 1e3, 1)} кН. Высотно-скоростные характеристики — по "
             f"модели Mattingly (θ-break, дроссельное отношение).</p>")
    rows = pr["decks"]["max"]
    alts = sorted({x["h_m"] for x in rows})
    machs = sorted({x["mach"] for x in rows})[::2]
    tab = []
    for h in alts:
        line = [f"{h:.0f}"]
        for M in machs:
            x = next(z for z in rows if z["h_m"] == h and z["mach"] == M)
            line.append(x["thrust_N"] / 1e3)
        tab.append(line)
    s.append("<h3>Тяга на максимальном режиме, кН</h3>")
    s.append(_table(tab, ["H, м"] + [f"M {m:.1f}" for m in machs]))
    if "propeller" in pr:
        pp = pr["propeller"]
        kind = "ДВС с наддувом" if pp["kind"] == "piston" and pp["supercharged"] else \
            ("ДВС" if pp["kind"] == "piston" else "ТВД")
        s.append(f"<h3>Воздушный винт ({kind}, {'толкающий' if pp['placement'] == 'pusher' else 'тянущий'})</h3>")
        st, cr = pp["static"], pp["cruise"]
        s.append(_table([
            ["Диаметр, м / лопастей / обороты, об/мин / вращение",
             f"{pp['diameter_m']:.2f} / {pp['blades']} / {pp['rpm']:.0f} / {'правое' if pp['rotation'] == 'right' else 'левое'}"],
            ["Мощность на валу (одного), кВт", f"{st['power_kW']:.1f}", f"{cr['power_kW']:.1f}"],
            ["Тяга (одного), Н", f"{st['thrust_N']:.0f}", f"{cr['thrust_N']:.0f}"],
            ["КПД винта", "—", f"{cr['eta']:.3f}"],
            ["Поступь J / CT / CP", f"— / {st['CT']:.3f} / {st['CP']:.3f}", f"{cr['J']:.2f} / {cr['CT']:.3f} / {cr['CP']:.3f}"],
            ["Число Маха конца лопасти", f"{st['tip_mach']:.2f}", f"{cr['tip_mach']:.2f}"],
            ["Крутящий момент, Н·м", f"{st['torque_Nm']:.0f}", f"{cr['torque_Nm']:.0f}"],
            ["Тяга на 1 кВт, Н", f"{st['thrust_per_kW_N']:.1f}", f"{cr['thrust_per_kW_N']:.1f}"],
            ["Нагрузка на диск, Н/м² / на мощность, кг/кВт",
             f"{pp['disc_loading_N_m2']:.0f} / {pp['power_loading_kg_kW']:.2f}"],
        ], ["Параметр", "На месте, H = 0", f"Крейсер, H = {cr['h_m']:.0f} м"]))
        s.append(_table([[x["h_m"], x["power_kW"]] for x in pr["power_lapse"]], ["H, м", "Мощность (все), кВт"]))
    s.append(_figs(r, "propulsion"))
    return s


def _sec_prop_sizing(r):
    ps = r.get("prop_sizing")
    if not ps:
        return []
    cur = ps["current"]
    rng = ps.get("feasible_range_m")
    s = ["<h2>Подбор диаметра воздушного винта</h2>",
         f"<p>Перебор диаметров при {ps['rpm']:.0f} об/мин. С ростом диаметра уменьшаются индуктивные потери, но "
         "растут профильная мощность лопастей и число Маха конца лопасти и уменьшаются зазоры, поэтому у винта "
         f"есть оптимальный диаметр. Цель подбора — {html.escape(ps['goal_label'])} (propulsion.prop_sizing_goal). "
         f"Текущий диаметр {cur['diameter_m']:.2f} м, допустимый диапазон "
         + (f"{rng[0]:.2f}…{rng[1]:.2f} м" if rng else "— нет") + ", рекомендуемый "
         + (f"<b>{ps['recommended_m']:.2f} м</b>" if ps.get("recommended_m") else "—") + ".</p>"]
    lims = [x for x in (ps.get("limit_low"), ps.get("limit_high")) if x]
    if lims:
        s.append("<p>Границы диапазона: " + "; ".join(html.escape(x) for x in lims) + ".</p>")
    s.append(_table([[o["label"], o["diameter_m"], f"{_f(o['value'])} {o['unit']}"] for o in ps["optima"].values()],
                    ["Цель", "Оптимальный D, м", "Значение"]))
    for n in ps["notes"]:
        s.append(f"<div class='warn'>{html.escape(n)}</div>")
    s.append(_figs(r, "prop_sizing"))

    def g(x, k, n=2):
        v = x.get(k)
        return "—" if v is None else f"{v:.{n}f}"
    rows = [[f"{x['diameter_m']:.3f}", f"{x['static_thrust_N']:.0f}", g(x, "roc_ms"), f"{x['takeoff_m']:.0f}",
             g(x, "eta_cruise", 3), g(x, "fuel_cruise_kg_h"), f"{x['tip_mach_static']:.2f} / {x['tip_mach_cruise']:.2f}",
             g(x, "ground_clearance_m"), g(x, "plume_clearance_m"),
             _ok(x["ok"], "да", "нет: " + html.escape("; ".join(x["limits"])))] for x in ps["rows"]]
    head = ["D, м", "Тяга на месте, Н", "Vy, м/с", "Взлётная дист., м", "КПД крейс.", "Расход, кг/ч",
            "Mконца место / крейсер", "Зазор до земли, м", "Зазор до струи, м", "Ограничения"]
    for col in (8, 7):
        if all(row[col] == "—" for row in rows):
            head.pop(col)
            for row in rows:
                row.pop(col)
    s.append(_table(rows, head))
    return s


def _sec_maneuver(r):
    if "maneuver" not in r:
        return []
    mv = r["maneuver"]
    d = mv["doghouse"]
    s = ["<h2>Манёвренность (энергетический метод)</h2>"]
    s.append(f"<p>Расчётная масса {_f(mv['mass_kg'], 0)} кг, тяговооружённость у земли "
             f"{_f(mv['thrust_to_weight_sl'])}, удельная нагрузка на крыло {_f(mv['wing_loading_kg_m2'], 0)} кг/м².</p>")
    rows = [["Высота анализа манёвра, м", d["h_m"]],
            ["Угловая скорость (corner speed), kt / M", f"{d['corner_speed_kt']:.0f} / {d['corner_mach']:.2f}"],
            ["Макс. предельная угл. скорость разворота, °/с",
             f"{d['max_instantaneous_rate']['deg_s']:.1f} (M {d['max_instantaneous_rate']['mach']:.2f})"]]
    if d.get("max_sustained_rate"):
        ms = d["max_sustained_rate"]
        rows.append(["Макс. установившаяся угл. скорость, °/с",
                     f"{ms['deg_s']:.1f} (M {ms['mach']:.2f}, n = {ms['n']:.1f})"])
    if mv.get("doghouse_mil", {}).get("max_sustained_rate"):
        ms = mv["doghouse_mil"]["max_sustained_rate"]
        rows.append(["То же без форсажа, °/с", f"{ms['deg_s']:.1f} (M {ms['mach']:.2f}, n = {ms['n']:.1f})"])
    ru = mv.get("rutowski") or {}
    if ru.get("reachable"):
        rows.append([f"Мин. время набора до H = {ru['target_h_m']:.0f} м, M {ru['target_mach']:.2f} "
                     "(траектория Рутовски), с", ru["time_s"]])
    for acc in mv.get("accelerations", []):
        t = acc["time_s"]
        rows.append([f"Разгон M {acc['from']:.2f} → {acc['to']:.2f} на H = {acc['h_m']:.0f} м, с",
                     f"{t:.0f}" if t is not None and t < 899 else f"не достигается (макс. M {acc['reached_mach']:.2f})"])
    s.append(_table(rows, ["Параметр", "Значение"]))
    s.append(_figs(r, "maneuver"))
    return s


def _sec_design(r):
    if "design" not in r:
        return []
    dz = r["design"]
    c, ms, w = dz["constraint"], dz["mission"], dz["weights"]
    s = ["<h2>Проектный анализ: ограничения, задача, массы</h2>", "<h3>Диаграмма ограничений (Mattingly)</h3>"]
    s.append(_table([[x["constraint"], x["required"], x["actual"], x["margin_pct"],
                      "да" if x["ok"] else "НЕТ"] for x in c["checks"]],
                    ["Требование", "Требуется", "Фактически", "Запас, %", "Выполнено"]))
    dp = c["design_point"]
    txt = (f"Проектная точка: W/S = {dp['ws']:.0f} Н/м², T/W = {dp['tw']:.3f}. "
           + ("Все требования выполнены." if c["all_ok"] else "Есть невыполненные требования — см. таблицу."))
    if c.get("optimum"):
        txt += (f" Минимальная T/W, удовлетворяющая всем ограничениям: {c['optimum']['tw']:.3f} при "
                f"W/S = {c['optimum']['ws']:.0f} Н/м².")
    s.append(f"<p>{txt}</p>")
    s.append(f"<h3>Расчёт боевой (транспортной) задачи «{html.escape(ms['name'])}»</h3>")
    kind = "Радиус действия" if ms["result_kind"] == "radius" else "Дальность"
    s.append(_table([[plots.SEG_RU.get(x["segment"], x["segment"]), x["mass_start_kg"], x["fuel_kg"], x["distance_km"], x["time_min"]]
                     for x in ms["segments"]], ["Этап", "Масса в начале, кг", "Топливо, кг", "Путь, км", "Время, мин"]))
    s.append(f"<p>{kind}: <b>{_f(ms['result_km'], 0)} км</b>; взлётная масса {_f(ms['tow_kg'], 0)} кг, "
             f"нагрузка {_f(ms['payload_kg'], 0)} кг, топливо {_f(ms['fuel_loaded_kg'], 0)} кг, "
             f"полётное время {_f(ms['block_time_h'])} ч. {'' if ms['feasible'] else '<span class=bad>Задача невыполнима</span>'}</p>")
    s.append(f"<h3>Массовая сводка (Raymer, класс II, коэффициенты «{w['method']}»)</h3>")
    s.append(_table([[RU.get(k, k), v] for k, v in w["components_kg"].items()] +
                    [["Масса пустого (оценка)", w["empty_mass_estimate_kg"]], ["Масса пустого (исходные)", w["oew_input_kg"]],
                     ["Расхождение, %", w["difference_pct"]]], ["Агрегат", "кг"]))
    s.append(f"<p>Расчётная перегрузка (разрушающая) {w['n_ultimate']:.2f}. Масса конструкции планера "
             f"{_f(w['structure_kg'], 0)} кг.</p>")
    s.append(_figs(r, "design"))
    return s


def _sec_tail(r):
    if "tail" not in r:
        return []
    t = r["tail"]
    cfg = {"conventional": "нормальная", "T": "Т-образная", "twin_boom": "двухбалочная"}.get(
        t["configuration"], t["configuration"])
    s = [f"<h2>Хвостовое оперение: плечо и компоновка ({cfg} схема)</h2>"]
    st = t["study"]
    c = st["current"]
    s.append(f"<p>Плечо ГО {t['htail_arm_m']:.2f} м, ВО {t['vtail_arm_m']:.2f} м (от фокуса крыла до фокуса "
             f"оперения). V_ГО = {c['VH']:.3f}, V_ВО = {c['VV']:.4f}, запас устойчивости на задней центровке "
             f"{100 * c['static_margin_aft']:.1f} % САХ. Плечо задаётся в исходных данных (htail.arm, vtail.arm), "
             "команда <code>aerocalc edit</code> или ползунки в 3D-просмотрщике.</p>")
    if "booms" in t:
        b, ly = t["booms"], t["layout"]
        s.append("<h3>Хвостовые балки</h3>")
        s.append(_table([
            ["Расстояние между балками, м", ly["spacing_m"]], ["Диаметр балки, мм", 1000 * ly["diameter_m"]],
            ["Длина балки, м", b["length_m"]], ["Размах / хорда ГО, м", f"{ly['htail_span_m']:.2f} / {ly['htail_chord_m']:.3f}"],
            ["Кили", "два, на концах балок" if ly["twin_fins"] else "один, в центре ГО"],
            ["Высота / корневая хорда киля, м", f"{ly['fin_height_m']:.2f} / {ly['fin_root_chord_m']:.3f}"],
            ["Скоростной напор qD, Па", b["q_D_Pa"]],
            ["Нагрузка ГО на балку (эксплуат.), Н", b["F_htail_per_boom_N"]],
            ["Нагрузка киля на балку, Н", b["F_fin_per_boom_N"]],
            ["Изгибающий момент вертикальный / боковой, Н·м", f"{b['M_vertical_Nm']:.0f} / {b['M_lateral_Nm']:.0f}"],
            ["Крутящий момент, Н·м", b["torque_Nm"]],
            ["Толщина стенки: по прочности / по жёсткости / принятая, мм",
             f"{1e3 * b['wall_required_m']:.2f} / {1e3 * b['wall_stiffness_m']:.2f} / {1e3 * b['wall_m']:.2f}"],
            ["Стенку определяет", b["wall_driver"]],
            ["Масса двух балок, кг", b["mass_total_kg"]],
            ["Частота изгиба / кручения балки с оперением, Гц", f"{b['f_bending_hz']:.1f} / {b['f_torsion_hz']:.1f}"],
            ["Прогиб конца / поворот ГО / закрутка балки",
             f"{1e3 * b['tip_deflection_m']:.1f} мм / {b['htail_rotation_deg']:.2f}° / {b['boom_twist_deg']:.2f}°"],
        ], ["Параметр", "Значение"]))
        for n_ in b["notes"]:
            s.append(f"<div class='warn'>{html.escape(n_)}</div>")
    s.append("<h3>Выбор плеча оперения</h3>")
    rows = st["rows"][::2]
    hdr = ["Плечо ГО, м", "V_ГО", "V_ВО", "Фокус, % САХ", "Запас (зад.), % САХ", "S_ГО при исх. V_ГО, м²"]
    data = [[x["htail_arm_m"], x["VH"], x["VV"], 100 * x["neutral_point_mac"], 100 * x["static_margin_aft"],
             x["htail_area_for_base_VH_m2"]] + ([x["boom_mass_kg"], x["boom_f_bending_hz"]] if "boom_mass_kg" in x else [])
            for x in rows]
    if rows and "boom_mass_kg" in rows[0]:
        hdr += ["Масса балок, кг", "f изгиба, Гц"]
    s.append(_table(data, hdr))
    s.append(_figs(r, "tail"))
    return s


def _sec_datasheet(r):
    ds = r.get("datasheet") or []
    if not ds:
        return []
    s = ["<h2>Сводная ведомость характеристик</h2>"]
    rows, last = [], None
    for x in ds:
        if x["group"] != last:
            rows.append([Raw(f"<b>{html.escape(x['group'])}</b>"), "", ""])
            last = x["group"]
        rows.append([x["parameter"], x["value"], x["unit"]])
    s.append(_table(rows, ["Параметр", "Значение", "Ед."]))
    return s


def _sec_ground(r):
    g = r.get("ground")
    if not g or g["type"] == "none":
        return []
    kind = {"tricycle": "трёхопорное с носовой опорой", "taildragger": "с хвостовой опорой"}[g["type"]]
    s = [f"<h2>Шасси: геометрия, касание хвостом и винтом</h2><p>Шасси {kind}. Высота оси фюзеляжа "
         f"{g['axis_height_m']:.2f} м, основные опоры в {g['main_gear_x_m']:.2f} м от носа, колея {g['track_m']:.2f} м. "
         f"Потребный угол тангажа: на отрыве {g['liftoff_attitude_deg']:.1f}°, на касании "
         f"{g['touchdown_attitude_deg']:.1f}°.</p>"]
    s.append(_table([[c["name"], _ok(c["ok"], "да", "НЕТ"), c["value"]] for c in g["checks"]],
                    ["Проверка", "Выполнена", "Значение"]))
    return s


def _sec_wind(r):
    w = r.get("wind")
    if not w:
        return []
    vg = w["vertical_gust"]
    s = ["<h2>Ветер, порывы и турбулентность</h2>",
         "<p>Линейная модель динамики полёта в возмущённой атмосфере. Дискретные порывы 1−cos и сдвиг ветра — "
         "рули зажаты; турбулентность (Драйден, MIL-F-8785C) — с удержанием тангажа и крена пилотом. "
         "Нестационарный подъём при входе в порыв — функция Кюсснера. 3D-анимация реакции самолёта — "
         "в <code>viewer.html</code>, режим «Ветер и порывы».</p>",
         f"<h3>Вертикальный порыв 1−cos (H = {vg['H_reg_m']:.1f} м, μg = {vg['mu_g']:.1f}, Kg = {vg['K_g']:.3f})</h3>"]
    s.append(_table([[x["speed"], x["V_kt"], x["Ude_ms"], x["dn_peak"], x["dn_pratt"], x["ratio"], x["alpha_peak_deg"],
                      x["theta_peak_deg"], x["dh_max_m"]] for x in vg["rows"]],
                    ["Скорость", "V, kt EAS", "Ude, м/с", "Δn расчёт", "Δn Пратт", "отношение", "α пик, °",
                     "θ пик, °", "подброс, м"]))
    s.append(f"<p>Наибольшая перегрузка на VC при длине порыва H = {vg['worst_H_m']:.1f} м: Δn = {vg['worst_dn']:.2f}.</p>")
    lg = w["lateral_gust"]
    s.append("<h3>Боковой порыв 1−cos на VC</h3>")
    s.append(_table([["Скольжение пик, °", lg["beta_peak_deg"]], ["Крен пик, °", lg["phi_peak_deg"]],
                     ["Боковая перегрузка пик", lg["ny_peak"]], ["Нагрузка на ВО пик, Н", lg["vtail_load_peak_N"]],
                     ["Изменение курса через 6 с, °", lg["psi_final_deg"]]], ["Параметр", "Значение"]))
    sh = w["wind_shear"]
    s.append("<h3>Сдвиг ветра на заходе на посадку</h3>")
    s.append(_table([["Скорость захода, kt (1.3·VS0)", sh["V_app_kt"]],
                     ["Потеря встречного ветра / нисходящий поток, м/с", f"{sh['headwind_loss_ms']:.0f} / {sh['downdraft_ms']:.0f}"],
                     ["Минимальная скорость, kt / доля VS0", f"{sh['V_min_kt']:.1f} / {sh['V_min_over_VS0']:.2f}"],
                     ["Потеря высоты за 40 с без действий пилота, м", sh["h_loss_m"]]], ["Параметр", "Значение"]))
    s.append("<h3>Непрерывная турбулентность</h3>")
    s.append(_table([[x["condition"], x["intensity"], x["sigma_w_ms"], x["n_rms"], x["n_peak"], x["phi_peak_deg"],
                      x["theta_rms_deg"], x["V_rms_kt"], x["ride"]] for x in w["turbulence"]],
                    ["Режим", "Интенсивность", "σw, м/с", "СКО Δn", "пик Δn", "крен пик, °", "СКО θ, °",
                     "СКО V, kt", "Оценка"]))
    cw = w["crosswind"]
    s.append("<h3>Боковой ветер на посадке</h3>")
    s.append(_table([["Скорость захода, kt", cw["V_app_kt"]],
                     ["Предельный боковой ветер (скольжение), м/с / kt", f"{cw['limit_ms']:.1f} / {cw['limit_ms'] / 0.5144:.0f}"],
                     ["Ограничивает", cw["limit_reason"]],
                     ["Требование CS-23.233: ≥ 0.2·VS0, м/с", cw["required_ms"]],
                     ["Выполнено", _ok(cw["ok"])]], ["Параметр", "Значение"]))
    s.append(_table([[q["crosswind_ms"], q["crab_deg"], q["aileron_deg"], q["rudder_deg"], q["bank_deg"], _ok(q["ok"], "да", "нет")]
                     for q in cw["rows"] if q["crosswind_ms"] in (0, 3, 5, 7, 10, 12, 15, 20)],
                    ["Ветер, м/с", "Снос, °", "Элероны, °", "Руль напр., °", "Крен, °", "Допустимо"]))
    pk = w["parked"]
    s.append("<h3>Стоянка в ветер и влияние ветра на взлёт и посадку</h3>")
    s.append(_table([["Ветер, при котором пустой самолёт отрывается (спереди), м/с", pk["wind_lift_empty_ms"]],
                     ["Ветер опрокидывания вбок (пустой), м/с", pk["wind_overturn_ms"]],
                     ["Швартовка обязательна при среднем ветре выше, м/с", pk["tie_down_above_ms"]]],
                    ["Параметр", "Значение"]))
    s.append(_table([[q["wind_ms"], q["takeoff_roll_m"], q["takeoff_50ft_m"], q["landing_m"]] for q in w["field"]],
                    ["Ветер, м/с (+встр.)", "Разбег, м", "Взлёт до 15 м, м", "Посадка с 15 м, м"]))
    s.append(_table([[q["wind_ms"], q["ground_speed_kt"], q["range_factor"]] for q in w["range_factor"]],
                    ["Встречный ветер, м/с", "Путевая скорость, kt", "Доля дальности"]))
    s.append(_figs(r, "wind"))
    for n_ in w["warnings"]:
        s.append(f"<div class='warn'>{html.escape(n_)}</div>")
    return s


def _sec_pyro(r):
    p = r.get("pyro")
    if not p:
        return []
    s = ["<h2>Пиротехнический старт: полный расчёт</h2>",
         "<p>Отдельная программа пиростарта по модели самолёта (блок launch, силовая установка, положение винта): "
         "нестационарная баллистика, продольное и боковое движение, отказы, площадки, прочность корпуса и "
         "направляющей, струя, винт, статистические испытания. Подробный отчёт — <code>pyro_report.html</code>.</p>"]
    s.append(_table([[k, _f(v)] for k, v in p["summary"].items()], ["Показатель", "Значение"]))
    s.append(_table([[c["item"], "не подтверждено" if c["ok"] is None else _ok(c["ok"])] for c in p["conclusion"]],
                    ["Требование", "Результат"]))
    return s


def _sec_launch(r):
    if "launch" not in r:
        return []
    lc = r["launch"]
    p = lc["params"]
    s = ["<h2>Пиротехнический старт</h2>"]
    if "ground" in lc:
        g = lc["ground"]
        s.append("<p>Разбег с твердотопливными ускорителями (RATO).</p>")
        s.append(_table([["Скорость отрыва, kt", g["v_lof_kt"]],
                         ["Разбег без ускорителей, м / с", f"{g['ground_roll_normal_m']:.0f} / {g['time_normal_s']:.1f}"],
                         ["Разбег с ускорителями, м / с", f"{g['ground_roll_rato_m']:.0f} / {g['time_rato_s']:.1f}"],
                         ["Сокращение разбега, %", g["reduction_pct"]],
                         ["Суммарный импульс, Н·с", g["total_impulse_Ns"]],
                         ["Масса топлива ускорителей, кг", g["propellant_mass_kg"]]], ["Параметр", "Значение"]))
        return s
    n = lc["nominal"]
    s.append(f"<p>Старт с направляющей длиной {p['rail_length_m']:.2f} м под углом {p['rail_angle_deg']:.0f}°: "
             f"{p['booster_count']} ускоритель(я) по {p['booster_thrust_N']:.0f} Н, {p['booster_burn_s']:.2f} с, "
             f"профиль тяги «{p['thrust_profile']}», наклон тяги {p['booster_angle_deg']:.0f}°, смещение линии тяги "
             f"от ЦМ {1000 * p['thrust_line_offset_m']:.0f} мм; маршевый двигатель "
             f"{'включён' if p['engine_on'] else 'выключен'}, автопилот тангажа {'включён' if p['autopilot'] else 'выключен'}. "
             f"Итог: {_ok(n['ok'], 'старт обеспечен', 'старт НЕ обеспечен')}.</p>")
    for v in n["verdict"]:
        s.append(f"<div class='warn'>{html.escape(v)}</div>" if not n["ok"] or "обеспечен" not in v
                 else f"<p>{html.escape(v)}</p>")
    rq = lc["required"]
    s.append(_table([
        ["Стартовая масса (с ускорителями), кг", n["launch_mass_kg"]],
        ["Масса топлива ускорителей, кг", n["propellant_mass_kg"]],
        ["Суммарный импульс, Н·с", n["total_impulse_Ns"]],
        ["VS взлётн. / безопасная скорость, kt", f"{n['VS_takeoff_kt']:.0f} / {n['V_safe_kt']:.0f}"],
        ["Сход с направляющей: время, с / V, kt / V/VS",
         f"{n['rail_exit']['t_s']:.2f} / {n['rail_exit']['V_kt']:.1f} / {n['rail_exit']['V_over_VS']:.2f}"],
        ["Выгорание: V, kt / V/VS / высота, м",
         f"{n['burnout']['V_kt']:.1f} / {n['burnout']['V_over_VS']:.2f} / {n['burnout']['h_m']:.1f}"],
        ["Макс. продольная перегрузка nx", n["n_x_max"]],
        ["Нормальная перегрузка nz (мин / макс)", f"{n['n_z_range'][0]:.2f} / {n['n_z_range'][1]:.2f}"],
        ["Макс. угол атаки / угол сваливания, °", f"{n['alpha_max_deg']:.1f} / {n['alpha_stall_deg']:.1f}"],
        ["Отклонение тангажа от заданного, °", n["theta_deviation_deg"]],
        ["Просадка ниже точки схода, м", n["sink_below_exit_m"]],
        ["Мин. V/VS после выгорания", n["min_V_over_VS_after_burnout"]],
        [f"Через {n['end']['t_s']:.1f} с: V, kt / H, м / θ траект., °",
         f"{n['end']['V_kt']:.0f} / {n['end']['h_m']:.0f} / {n['end']['gamma_deg']:.1f}"],
        ["Потребная тяга ускорителей (V ≥ k·VS к выгоранию), Н",
         rq["thrust_N"] if rq["found"] else "не найдена"],
    ] + ([["Запас по тяге, %", rq["current_margin_pct"]],
          ["Потребное топливо при Isp, кг", rq["propellant_kg"]]] if rq["found"] and "current_margin_pct" in rq else []),
        ["Параметр", "Значение"]))
    s.append("<h3>Влияние длины направляющей</h3>")
    s.append(_table([[x["rail_length_m"], x["V_exit_kt"], x["sink_m"], x["alpha_max_deg"],
                      "да" if x["ok"] else "нет"] for x in lc["rail_study"]],
                    ["Длина, м", "V схода, kt", "Просадка, м", "α max, °", "Старт обеспечен"]))
    sn = lc["sensitivity"]
    rng = sn["allowed_range_ap_m"]
    s.append("<h3>Чувствительность к смещению линии тяги ускорителя от центра масс</h3>")
    s.append(f"<p>Допустимый диапазон смещения (с автопилотом): "
             f"{'%.0f…%.0f мм' % (1000 * rng[0], 1000 * rng[1]) if rng else 'нет'} в исследованном интервале.</p>")
    s.append(_table([[1000 * x["offset_m"], x["theta_dev_ap_deg"], x["alpha_max_ap_deg"], "да" if x["ok_ap"] else "нет",
                      x["theta_dev_free_deg"], x["alpha_max_free_deg"], "да" if x["ok_free"] else "нет"]
                     for x in sn["rows"]],
                    ["Смещение, мм", "Δθ АП, °", "α max АП, °", "Норма АП", "Δθ без АП, °", "α max без АП, °",
                     "Норма без АП"]))
    s.append(_figs(r, "launch"))
    return s


def _sec_flutter(r):
    if "flutter" not in r:
        return []
    fl = r["flutter"]
    s = ["<h2>Аэроупругость: флаттер</h2>"]
    s.append(f"<p>Метод: {html.escape(fl['method'])}, {fl['n_modes']} тонов, конструкционное демпфирование "
             f"g = {fl['structural_damping']:.3f}. Собственные частоты: "
             + ", ".join(f"{f:.1f}" for f in fl["modal_freqs_hz"]) + " Гц.</p>")
    rows = []
    for k, cs in fl["cases"].items():
        for x in cs["crossings"]:
            rows.append([k, x["mode"], x["criterion"], x["V_eas_kt"], x["V_tas_kt"], x["f_hz"]])
    if rows:
        s.append(_table(rows, ["Высота", "Тон", "Критерий", "V EAS, kt", "V TAS, kt", "f, Гц"]))
    s.append(f"<p>{_ok(fl['ok'], 'Норма по флаттеру выполнена', 'Норма по флаттеру НЕ выполнена')}: "
             f"{html.escape(fl['verdict'])}.</p>")
    s.append(_figs(r, "flutter"))
    return s


def _sec_fatigue(r):
    if "fatigue" not in r:
        return []
    fa = r["fatigue"]
    cr = fa["crack"]
    s = ["<h2>Усталость и живучесть (damage tolerance)</h2>"]
    s.append(f"<p>Спектр нагружения: «{fa['spectrum']}» ({html.escape(fa['spectrum_note'])}). Напряжение в нижней "
             f"панели у корня при 1g: {fa['sigma_1g_MPa']:.1f} МПа, при эксплуатационной перегрузке "
             f"{fa['sigma_limit_MPa']:.0f} МПа; Kt = {fa['kt']:.1f}.</p>")
    s.append(_table([[f"{x['n_min']:.1f} … {x['n_max']:.1f}", x["cycles_per_1000h"], x["sigma_max_MPa"],
                      x["sigma_min_MPa"], x["N_allow"], x["damage"]] for x in fa["cycles"]],
                    ["Цикл перегрузки", "Циклов/1000 ч", "σmax, МПа", "σmin, МПа", "N допуст.", "Повреждение"]))
    s.append(_table([["Суммарное повреждение на 1000 ч (Майнер)", fa["damage_per_1000h"]],
                     ["Расчётная долговечность, ч", fa["fatigue_life_h"]],
                     ["Безопасный ресурс (с коэфф. надёжности), ч", fa["safe_life_h"]],
                     ["Назначенный ресурс, ч", fa["design_life_h"]],
                     ["Начальный дефект, мм", cr["a0_mm"]], ["Критическая длина трещины, мм", cr["a_crit_mm"]],
                     ["Время роста трещины до критической, ч", cr["growth_life_h"]],
                     ["Интервал осмотров, ч", cr["inspection_interval_h"]]], ["Параметр", "Значение"]))
    s.append(f"<p>Безопасный ресурс: {_ok(fa['safe_life_ok'])}. Живучесть: {_ok(cr['ok'])}.</p>")
    s.append(_figs(r, "fatigue"))
    return s


def _sec_dynamics(r):
    if "dynamics" not in r:
        return []
    dy = r["dynamics"]
    s = ["<h2>Динамика полёта и характеристики управляемости</h2>",
         f"<p>Линеаризованные уравнения движения (продольное и боковое), уровни по MIL-F-8785C, класс самолёта "
         f"{html.escape(str(dy['aircraft_class']))}. Уровень 1 — отличные характеристики, 2 — приемлемые "
         f"с повышенной нагрузкой на лётчика, 3 — управляем, но на пределе.</p>"]
    for c in dy["conditions"]:
        lon, lat, lv = c["longitudinal"], c["lateral"], c["levels"]
        sp, ph, dr = lon["short_period"], lon["phugoid"], lat["dutch_roll"]
        s.append(f"<h3>{html.escape(c['name'])}: H = {c['h_m']:.0f} м, M = {c['mach']:.2f}, "
                 f"V = {c['V_kt']:.0f} kt, m = {c['mass_kg']:.0f} кг, категория {c['category']}</h3>")
        if sp.get("aperiodic"):
            sp_txt = ("апериодическое, неустойчиво (T₂ = " + _f(sp.get("t_double_s")) + " с)"
                      if sp.get("t_double_s") else "апериодическое")
        else:
            sp_txt = f"ωn = {sp['wn']:.2f} рад/с, ζ = {sp['zeta']:.2f}, CAP = {_f(c['cap'])}"
        ph_txt = (f"T = {ph['period_s']:.0f} с, ζ = {ph['zeta']:.3f}" if ph.get("period_s") else "апериодическое")
        dr_txt = (f"ωn = {dr['wn']:.2f} рад/с, ζ = {dr['zeta']:.3f}" if dr.get("zeta") is not None else "—")
        rl = lat["roll"]
        sl = lat["spiral"]
        sl_txt = (f"T₂ = {sl['t_double_s']:.0f} с (неуст.)" if sl.get("t_double_s") else
                  f"T½ = {sl['t_half_s']:.0f} с" if sl.get("t_half_s") else "—")
        rows = [[RU["short_period"], sp_txt, _lvl(lv["short_period"])],
                [RU["phugoid"], ph_txt, _lvl(lv["phugoid"])],
                [RU["dutch_roll"], dr_txt, _lvl(lv["dutch_roll"])],
                [RU["roll"], f"τ = {rl['tau_s']:.2f} с" if rl.get("tau_s") else "—", _lvl(lv["roll"])],
                [RU["spiral"], sl_txt, _lvl(lv["spiral"])]]
        if "sas" in c:
            sa = c["sas"]
            spc = sa["closed_loop"]["short_period"]
            rows.append(["Короткопериодическое с САУ (ЭДСУ)",
                         f"Kα = {sa['K_alpha_deg_per_deg']:.2f} °/°, Kq = {sa['K_q_deg_per_deg_s']:.2f} °/(°/с) → "
                         f"ωn = {spc.get('wn') or 0:.2f}, ζ = {spc.get('zeta') or 0:.2f}",
                         _lvl(sa["level_short_period"])])
        if "yaw_damper" in c:
            yd = c["yaw_damper"]
            d2 = yd["closed_loop"]["dutch_roll"]
            rows.append(["Голландский шаг с демпфером рыскания",
                         f"Kr = {yd['K_r_deg_per_deg_s']:.2f} °/(°/с) → ζ = {d2.get('zeta') or 0:.2f}",
                         _lvl(yd["level_dutch_roll"])])
        s.append(_table(rows, ["Движение", "Характеристики", "Уровень"]))
        tr = c["trim"]
        s.append(f"<p>Расход руля высоты на единицу перегрузки {tr['delta_e_per_g_deg']:.2f} °/g, "
                 f"α на 1g {tr['alpha_per_g_deg']:.2f}°, nα = {c['n_alpha']:.1f} g/рад, манёвренная точка "
                 f"{100 * tr['maneuver_point_mac']:.1f} % САХ (запас {100 * tr['maneuver_margin']:.1f} % САХ).</p>")
    dp = dy["conditions"][0]["departure"]
    s.append(f"<h3>Сваливание в штопор</h3><p>Cnβ,дин &lt; 0 при α = {_f(dp['alpha_cnb_dyn_negative'], 0)}°, "
             f"LCDP &lt; 0 при α = {_f(dp['alpha_lcdp_negative'], 0)}°, α сваливания {dp['alpha_stall_deg']:.1f}°. "
             f"Вывод: {html.escape(dp['verdict'])}.</p>")
    s.append(_figs(r, "dynamics"))
    return s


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

    if r.get("datasheet"):
        p = out / "datasheet.csv"
        import csv
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Раздел", "Параметр", "Значение", "Ед."])
            for x in r["datasheet"]:
                w.writerow([x["group"], x["parameter"], x["value"], x["unit"]])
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
