"""HTML-отчёт расчёта пиротехнического старта."""
from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np

from .. import plots
from ..plots import C, _fig, plt
from ..report import CSS, _f, _img, _table

KT = 0.514444


# ------------------------------------------------------------------ графики

def fig_motor(r):
    cur = r["motor"]["curves"]
    has_p = any(v["p_MPa"] for v in cur.values())
    fig, axs = plt.subplots(1, 2 if has_p else 1, figsize=(7.6, 3.6), squeeze=False)
    fig.suptitle("Ускоритель: тяга (сумма) и давление в камере по температуре заряда", x=0.02, ha="left",
                 fontsize=10, fontweight="bold")
    for i, (T, v) in enumerate(sorted(cur.items(), key=lambda kv: float(kv[0]))):
        axs[0, 0].plot(v["t"], np.array(v["F"]) / 1000, color=C[i % len(C)], label=f"{float(T):.0f} °C")
        if has_p and v["p_MPa"]:
            axs[0, 1].plot(v["t"], v["p_MPa"], color=C[i % len(C)], label=f"{float(T):.0f} °C")
    axs[0, 0].set_xlabel("t, с")
    axs[0, 0].set_ylabel("Тяга, кН")
    axs[0, 0].legend(fontsize=7)
    if has_p:
        mx = r["input"]["motor"]["case_mass_max_pressure_MPa"]
        axs[0, 1].axhline(mx, color="red", lw=0.8, ls="--", label="допустимое")
        axs[0, 1].set_xlabel("t, с")
        axs[0, 1].set_ylabel("p, МПа")
        axs[0, 1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_history(r):
    n = r["nominal"]
    h = n["history"]
    t = h["t"]
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True)
    fig.suptitle("Номинальный старт: переходный процесс", x=0.02, ha="left", fontsize=10, fontweight="bold")
    axs[0, 0].plot(t, h["V"], label="V путевая, м/с")
    axs[0, 0].plot(t, h["Va"], ls="--", label="V воздушная, м/с")
    axs[0, 0].axhline(n["VS_kt"] * KT, color="red", lw=0.8, ls="--", label="VS")
    axs[0, 0].axhline(n["V_safe_kt"] * KT, color="#e8743b", lw=0.8, ls=":", label="k·VS")
    axs[0, 0].legend(fontsize=7)
    axs[0, 1].plot(t, h["nx"], label="nx")
    axs[0, 1].plot(t, h["nz"], label="nz")
    axs[0, 1].legend(fontsize=7)
    axs[1, 0].plot(t, h["theta"], label="θ, °")
    axs[1, 0].plot(t, h["alpha"], label="α, °")
    axs[1, 0].plot(t, h["gamma"], label="θтр, °")
    axs[1, 0].axhline(n["alpha_stall_deg"], color="red", lw=0.8, ls="--", label="α св")
    axs[1, 0].legend(fontsize=7)
    axs[1, 1].plot(t, np.array(h["Tb"]) / 1000, label="Ускорители, кН")
    axs[1, 1].plot(t, np.array(h["Te"]) / 1000, label="Маршевый, кН")
    axs[1, 1].plot(t, h["de"], label="δв, °")
    axs[1, 1].plot(t, h["q"], label="q, °/с", lw=0.8)
    axs[1, 1].legend(fontsize=7)
    for a in axs[1]:
        a.set_xlabel("t, с")
    fig.tight_layout()
    return fig


def fig_trajectory(r):
    n = r["nominal"]
    h = n["history"]
    fig, ax = _fig("Траектории: самолёт, температура заряда, падение корпуса ускорителя")
    ax.plot(h["x"], h["z"], lw=2.2, label="самолёт (номинал)")
    for i, x in enumerate(r["temperatures"]):
        ax.plot(x["history"]["x"], x["history"]["z"],
                lw=0.9, ls="--", color=C[(i + 2) % len(C)], label=f"{x['T_C']:.0f} °C")
    if r.get("case"):
        p = np.array(r["case"]["path"])
        ax.plot(p[:, 0], p[:, 1], color="#6c8893", lw=1.2, ls=":", label="корпус ускорителя")
        ax.plot([r["case"]["impact_x_m"]], [0], "x", color="red", ms=8)
    if r.get("safety_zone"):
        ax.axvline(r["safety_zone"]["recommended_zone_m"], color="red", lw=0.8, ls="--", label="граница зоны")
    inp = r["input"]["launcher"]
    g = np.radians(inp["angle_deg"])
    L = inp["rail_length_m"]
    x0, z0 = h["x"][0], h["z"][0]
    ax.plot([x0, x0 + L * np.cos(g)], [z0, z0 + L * np.sin(g)], color="k", lw=3, label="направляющая")
    ax.set_xlabel("x, м")
    ax.set_ylabel("H, м")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    return fig


def fig_chart(r):
    d = r["design_chart"]
    kf, kt = np.array(d["thrust_scale"]), np.array(d["time_scale"])
    F = kf * d["F_mean_N"] / 1000
    tb = kt * d["burn_s"]
    V = np.array(d["V_over_VS"])
    NX = np.array(d["n_x_max"])
    OK = np.array(d["ok"], float)
    fig, ax = _fig("Проектная диаграмма ускорителя: средняя тяга × время работы")
    ax.contourf(tb, F, OK, levels=[-0.5, 0.5, 1.5], colors=["#f6d5d5", "#d7f0df"], alpha=0.8)
    cs = ax.contour(tb, F, V, levels=[1.0, d["required_V_over_VS"], 1.5, 2.0], colors=C[0], linewidths=1)
    ax.clabel(cs, fmt=lambda v: f"V/VS={v:.2f}", fontsize=7)
    cn = ax.contour(tb, F, NX, levels=[d["n_x_allow"] / 2, d["n_x_allow"]], colors=C[1], linewidths=1, linestyles="--")
    ax.clabel(cn, fmt=lambda v: f"nx={v:.0f}", fontsize=7)
    tt = np.linspace(tb.min(), tb.max(), 50)
    I0 = d["F_mean_N"] * d["burn_s"]
    ax.plot(tt, I0 / tt / 1000, color="#999", lw=0.8, ls=":", label="постоянный импульс")
    ax.plot([d["burn_s"]], [d["F_mean_N"] / 1000], "o", color="k", label="расчётный ускоритель")
    ax.set_ylim(F.min(), F.max())
    ax.set_xlabel("Время работы, с")
    ax.set_ylabel("Средняя тяга (сумма), кН")
    ax.legend(fontsize=7, loc="upper right")
    ax.text(0.01, 0.02, "зелёная область — все критерии выполнены", transform=ax.transAxes, fontsize=7)
    return fig


def fig_thrust_line(r):
    tl = r["thrust_line"]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    fig.suptitle("Смещение и перекос линии тяги ускорителя", x=0.02, ha="left", fontsize=10, fontweight="bold")
    e = [1000 * x["offset_m"] for x in tl["offset"]]
    axs[0].plot(e, [x["theta_dev_ap_deg"] for x in tl["offset"]], "o-", label="Δθ с автопилотом")
    axs[0].plot(e, [x["theta_dev_free_deg"] for x in tl["offset"]], "s--", label="Δθ без автопилота")
    axs[0].axhline(r["input"]["requirements"]["max_theta_dev_deg"], color="red", lw=0.8, ls="--")
    axs[0].set_xlabel("Смещение, мм (+ кабрирование)")
    axs[0].set_ylabel("°")
    axs[0].legend(fontsize=7)
    m = [x["misalignment_deg"] for x in tl["misalignment"]]
    axs[1].plot(m, [x["theta_dev_deg"] for x in tl["misalignment"]], "o-", label="Δθ")
    axs[1].plot(m, [x["alpha_max_deg"] for x in tl["misalignment"]], "^-", label="α max")
    axs[1].set_xlabel("Перекос, °")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_mc(r):
    mc = r["monte_carlo"]
    rows = mc["rows"]
    ok = np.array([x["ok"] for x in rows])
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 3.2))
    fig.suptitle(f"Статистические испытания: {mc['runs']} пусков, успешно {mc['success']}", x=0.02, ha="left",
                 fontsize=10, fontweight="bold")
    v = np.array([x["V_burnout_over_VS"] for x in rows])
    axs[0].hist(v, bins=25, color=C[0])
    axs[0].axvline(r["input"]["requirements"]["min_speed_factor"], color="red", lw=0.8, ls="--")
    axs[0].set_xlabel("V/VS к выгоранию")
    h = np.array([x["theta_dev_deg"] for x in rows])
    a = np.array([x["alpha_max_deg"] for x in rows])
    axs[1].scatter(a[ok], h[ok], s=6, color=C[2], label="успех")
    if (~ok).any():
        axs[1].scatter(a[~ok], h[~ok], s=10, color="red", label="отказ")
    axs[1].axhline(r["input"]["requirements"]["max_theta_dev_deg"], color="red", lw=0.8, ls="--")
    axs[1].set_xlabel("α max, °")
    axs[1].set_ylabel("Δθ, °")
    axs[1].legend(fontsize=6)
    ci = np.array([x["case_impact_x_m"] for x in rows if x["case_impact_x_m"] is not None])
    if len(ci):
        axs[2].hist(ci, bins=25, color=C[5])
    axs[2].set_xlabel("Падение корпуса, м")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ отчёт

def build_pyro_html(r: dict) -> str:
    m = r["meta"]
    inp = r["input"]
    a, ln, mo, env = inp["aircraft"], inp["launcher"], inp["motor"], inp["environment"]
    n = r["nominal"]
    s = [f"<header><h1>{html.escape(m['name'])}</h1><div class='meta'>{html.escape(m.get('company', ''))}"
         f" · Проект: {html.escape(m.get('project', ''))} · Ред. {html.escape(m.get('revision', ''))} · "
         f"{m['date']} · AeroCalc {m['version']}</div><p>{html.escape(m.get('description', ''))}</p></header>"]
    for w in r["warnings"]:
        s.append(f"<div class='warn'>{html.escape(w)}</div>")
    s.append("<h2>Сводка</h2><div class='kpi'>")
    for k, v in r["summary"].items():
        cls = " class='ok'" if v == "СТАРТ ОБЕСПЕЧЕН" else (" class='bad'" if v == "ТРЕБУЕТСЯ ДОРАБОТКА" else "")
        if isinstance(v, str) and "НЕ ПОДТВЕРЖД" in v:
            cls = " style='color:#b07a00'"
        s.append(f"<div><b{cls}>{_f(v)}</b><span>{html.escape(k)}</span></div>")
    s.append("</div><h3>Заключение</h3>")
    s.append(_table([[c["item"], "не подтверждено" if c["ok"] is None else ("выполнено" if c["ok"] else "НЕ выполнено")]
                     for c in r["conclusion"]],
                    ["Требование", "Результат"]))

    s.append("<h2>Исходные данные</h2>")
    s.append(_table([
        ["Самолёт", a.get("name") or "—"], ["Масса без ускорителя, кг", a["mass_kg"]],
        ["Площадь крыла, м² / САХ, м", f"{a['wing_area_m2']:.2f} / {a['mac_m']:.3f}"],
        ["CLα, 1/рад / α0, ° / CLmax", f"{a['CL_alpha']:.2f} / {a['alpha0_deg']:.1f} / {a['CLmax']:.2f}"],
        ["CD0 / k", f"{a['CD0']:.4f} / {a['k_induced']:.4f}"],
        ["Cmα / Cmq / Cmδв, 1/рад", f"{a['Cm_alpha']:.3f} / {a['Cm_q']:.2f} / {a['Cm_de']:.3f}"],
        ["Маршевый двигатель: статическая тяга, Н", a["engine_thrust_static_N"] if a["engine_on"] else "выключен"],
        ["Направляющая: длина, м / угол, °", f"{ln['rail_length_m']:.2f} / {ln['angle_deg']:.1f}"],
        ["Высота среза, м / трение / угол установки, °",
         f"{ln['height_m']:.2f} / {ln['friction']:.2f} / {ln['mount_incidence_deg']:.1f}"],
        ["Опоры от ЦМ (передняя / задняя), м", f"{ln['shoe_front_m']:+.2f} / {ln['shoe_rear_m']:+.2f}"],
        ["Ускорители: число / режим расчёта", f"{mo['count']} / {mo['mode']}"],
        ["Наклон оси / смещение линии тяги / перекос",
         f"{mo['angle_deg']:.1f}° / {1000 * mo['offset_m']:.1f} мм / {mo['misalignment_deg']:.2f}°"],
        ["Масса корпуса (одного), кг / задержка сброса, с", f"{mo['case_mass_kg']:.2f} / {mo['jettison_delay_s']:.2f}"],
        ["Высота площадки, м / температура, °C / встречный ветер, м/с",
         f"{env['altitude_m']:.0f} / {env['temperature_C']:.0f} / {env['headwind_ms']:.1f}"],
        ["Автопилот", "включён" if inp["control"]["autopilot"] else "выключен"],
    ], ["Параметр", "Значение"]))

    mn = r["motor"]["nominal"]
    s.append("<h2>Пороховой ускоритель</h2>")
    rows = [["Суммарный импульс (все), Н·с", r["motor"]["total_impulse_Ns"]],
            ["Масса топлива (всех), кг", r["motor"]["total_propellant_kg"]],
            ["Время работы, с", mn["burn_time_s"]], ["Тяга одного: средняя / макс., Н",
                                                    f"{mn['F_mean_N']:.0f} / {mn['F_max_N']:.0f}"],
            ["Удельный импульс, с", mn["isp_s"]]]
    if "pc_max_MPa" in mn:
        rows += [["Давление в камере: среднее / макс., МПа", f"{mn['pc_mean_MPa']:.2f} / {mn['pc_max_MPa']:.2f}"],
                 ["Kn (Sгор/Fкр)", f"{mn['Kn_range'][0]:.0f}…{mn['Kn_range'][1]:.0f}"],
                 ["Скорость горения, мм/с", mn["burn_rate_mm_s"]], ["Свод заряда, мм", 1000 * mn["web_m"]],
                 ["Объём заряда, л", mn["grain_volume_l"]], ["Площадь критического сечения, мм²", mn["throat_area_mm2"]],
                 ["Коэффициент тяги CF·η", mn["cf_mean"]],
                 ["Степень расширения: задана / оптимальная", f"{mo['nozzle']['expansion_ratio']:.1f} / {mn['expansion_optimal']:.1f}"],
                 ["Прогрессивность (Fкон/Fнач)", mn["progressivity"]]]
    s.append(_table(rows, ["Параметр", "Значение"]))
    s.append(_table([[x["T_C"], x["F_mean_N"], x["F_max_N"], x["burn_s"], x["impulse_Ns"],
                      "—" if x["pc_max_MPa"] is None else x["pc_max_MPa"]] for x in r["temperatures"]],
                    ["T заряда, °C", "F ср., Н", "F макс., Н", "Время, с", "Импульс, Н·с", "p макс., МПа"]))
    s.append(_img(fig_motor(r)))

    s.append("<h2>Номинальный старт</h2>")
    s.append(_table([[c["name"], "да" if c["ok"] else "НЕТ", c["value"]] for c in n["checks"]],
                    ["Критерий", "Выполнен", "Значение"]))
    ex = n["exit"]
    s.append(_table([
        ["Стартовая масса, кг", n["launch_mass_kg"]], ["VS / k·VS, kt", f"{n['VS_kt']:.1f} / {n['V_safe_kt']:.1f}"],
        ["Сход передней опоры, с", n["front_shoe_off_s"]],
        ["Сход с направляющей: t, с / V, kt / V/VS", f"{ex['t_s']:.3f} / {ex['V_kt']:.1f} / {ex['V_over_VS']:.2f}"],
        ["Клевок: угловая скорость на сходе, °/с / поворот, °", f"{ex['pitch_rate_deg_s']:+.1f} / {ex['tipoff_deg']:+.2f}"],
        ["Выгорание: t, с / V, kt / H, м", f"{n['burnout']['t_s']:.2f} / {n['burnout']['V_kt']:.1f} / {n['burnout']['h_m']:.1f}"],
        ["nx макс. / nz мин…макс", f"{n['n_x_max']:.2f} / {n['n_z_range'][0]:.2f}…{n['n_z_range'][1]:.2f}"],
        ["α макс. / α св, °", f"{n['alpha_max_deg']:.1f} / {n['alpha_stall_deg']:.1f}"],
        ["Отклонение тангажа, °", n["theta_dev_deg"]], ["Просадка ниже точки схода, м", n["sink_m"]],
        ["Мин. V/VS после выгорания", n["min_V_over_VS_post"]],
        [f"Через {n['end']['t_s']:.1f} с: V, kt / H, м / θтр, °",
         f"{n['end']['V_kt']:.0f} / {n['end']['h_m']:.0f} / {n['end']['gamma_deg']:.1f}"],
    ], ["Параметр", "Значение"]))
    s.append(_img(fig_history(r)))
    s.append(_img(fig_trajectory(r)))

    ld = r["loads"]
    s.append("<h2>Нагрузки</h2>")
    s.append(_table([["Передняя опора (ползун), Н", ld["shoe_front_N"]], ["Задняя опора, Н", ld["shoe_rear_N"]],
                     ["Узел крепления ускорителя (тяга − инерция корпуса), Н", ld["booster_mount_N"]],
                     ["Макс. тяга одного ускорителя, Н", ld["booster_thrust_max_N"]],
                     ["Инерционная сила корпуса ускорителя, Н", ld["case_inertial_N"]],
                     ["Продольная перегрузка оборудования nx", ld["equipment_n_x_max"]],
                     ["Продольная сила на 1 кг оборудования, Н", ld["equipment_load_per_kg_N"]]],
                    ["Нагрузка", "Значение"]))

    s.append("<h2>Температура заряда и ветер</h2>")
    s.append(_table([[x["T_C"], x["V_exit_kt"], x["V_burnout_kt"], x["V_burnout_over_VS"], x["n_x_max"],
                      x["alpha_max_deg"], x["min_height_m"], "да" if x["ok"] else "НЕТ: " + ", ".join(x["failed"])]
                     for x in r["temperatures"]],
                    ["T, °C", "V схода, kt", "V выгор., kt", "V/VS", "nx", "α max, °", "H мин, м", "Старт"]))
    s.append(_table([[x["headwind_ms"], x["V_exit_air_kt"], x["V_burnout_over_VS"], x["alpha_max_deg"],
                      x["min_height_m"], x["case_impact_x_m"], "да" if x["ok"] else "НЕТ"] for x in r["wind"]],
                    ["Встречный ветер, м/с", "V возд. схода, kt", "V/VS выгор.", "α max, °", "H мин, м",
                     "Падение корпуса, м", "Старт"]))

    s.append("<h2>Подбор ускорителя</h2>")
    rq = r["required"]
    if rq.get("found"):
        s.append(f"<p>На холодном заряде ({rq['cold_T_C']:.0f} °C) все критерии выполняются при тяге не менее "
                 f"{rq['F_mean_required_N']:.0f} Н (импульс {rq['impulse_required_Ns']:.0f} Н·с) — "
                 f"запас {rq['margin_pct']:.0f} %.</p>")
        if "F_mean_max_N" in rq:
            s.append(f"<p>На горячем заряде ({rq['hot_T_C']:.0f} °C) тягу можно увеличить до {rq['F_mean_max_N']:.0f} Н "
                     f"(+{rq['upper_margin_pct']:.0f} %) без нарушения критериев (перегрузка, угол атаки, тангаж).</p>")
    else:
        s.append("<p class='bad'>Подходящая тяга при заданном времени работы не найдена (до ×4 номинала).</p>")
    s.append(_img(fig_chart(r)))

    s.append("<h2>Пусковая установка</h2>")
    s.append(_table([[x["rail_length_m"], x["V_exit_kt"], x["tipoff_deg_s"], x["min_height_m"], x["alpha_max_deg"],
                      "да" if x["ok"] else "НЕТ"] for x in r["launcher_study"]["rail"]],
                    ["Длина, м", "V схода, kt", "q на сходе, °/с", "H мин, м", "α max, °", "Старт"]))
    s.append(_table([[x["angle_deg"], x["min_height_m"], x["V_burnout_over_VS"], x["alpha_max_deg"], x["theta_dev_deg"],
                      "да" if x["ok"] else "НЕТ"] for x in r["launcher_study"]["angle"]],
                    ["Угол, °", "H мин, м", "V/VS выгор.", "α max, °", "Δθ, °", "Старт"]))

    tl = r["thrust_line"]
    s.append("<h2>Линия тяги ускорителя</h2>")
    oa, ma = tl["offset_allowed_m"], tl["misalignment_allowed_deg"]
    s.append(f"<p>Допустимое смещение линии тяги от ЦМ (с автопилотом, в исследованном диапазоне ±40 мм): "
             f"{'%.0f…%+.0f мм' % (1000 * oa[0], 1000 * oa[1]) if oa else 'нет'}; допустимый перекос: "
             f"{'%.1f…%+.1f°' % (ma[0], ma[1]) if ma else 'нет'}.</p>")
    s.append(_img(fig_thrust_line(r)))

    mc = r["monte_carlo"]
    if mc["runs"]:
        s.append("<h2>Статистические испытания (Монте-Карло)</h2>")
        d = r["input"]["dispersion"]
        s.append(f"<p>{mc['runs']} пусков со случайными отклонениями (1σ): тяга {d['thrust_pct']} %, время работы "
                 f"{d['burn_time_pct']} %, перекос {d['misalignment_deg']}°, смещение {1000 * d['offset_m']:.0f} мм, "
                 f"масса {d['mass_pct']} %, Cmα {d['Cm_alpha_pct']} %, ветер {d['headwind_ms']} м/с, температура "
                 f"заряда {d['temperature_C']} °C. Успешно: {mc['success']} — вероятность {mc['probability']:.3f}, "
                 f"нижняя граница с доверием 95 % — {mc['probability_low95']:.3f}.</p>")
        if mc["failure_modes"]:
            s.append(_table([[k, v] for k, v in sorted(mc["failure_modes"].items(), key=lambda kv: -kv[1])],
                            ["Нарушенный критерий", "Число пусков"]))
        names = {"V_burnout_over_VS": "V/VS к выгоранию", "n_x_max": "nx макс.", "alpha_max_deg": "α макс., °",
                 "min_height_m": "мин. высота, м", "theta_dev_deg": "Δθ, °", "case_impact_x_m": "падение корпуса, м"}
        s.append(_table([[names[k], v["mean"], v["std"], v["min"], v["p01"], v["p99"], v["max"]]
                         for k, v in mc["stats"].items() if v],
                        ["Параметр", "Среднее", "σ", "Мин", "1 %", "99 %", "Макс"]))
        s.append(_img(fig_mc(r)))
    if r.get("safety_zone"):
        z = r["safety_zone"]
        s.append("<h2>Зона безопасности</h2>")
        s.append(f"<p>Дальность падения сброшенного корпуса ускорителя: {z['case_impact_min_m']:.0f}…"
                 f"{z['case_impact_max_m']:.0f} м от пусковой установки по направлению пуска. Рекомендуемая "
                 f"запретная зона: <b>{z['recommended_zone_m']:.0f} м</b> ({html.escape(z['note'])}). "
                 "Зону действия струи ускорителя за ПУ и разлёт при аварийном пуске определяйте по документации "
                 "на ускоритель.</p>")
    s.append("<footer>Расчёт выполнен по модели продольного движения (3 степени свободы) с участками движения по "
             "направляющей и схода опор, квазистационарной внутренней баллистикой порохового двигателя и "
             "полуэмпирической аэродинамикой. Не учитываются боковое движение, упругость направляющей и самолёта, "
             "газодинамическое воздействие струи на ПУ и оперение. Результаты — для проектирования и подготовки "
             "испытаний; окончательные параметры подтверждаются стендовыми и лётными испытаниями. "
             f"Время расчёта {m.get('runtime_s', 0):.1f} с.</footer>")
    body = "".join(s)
    num = iter(range(1, 100))
    body = re.sub(r"<h2>", lambda _m: f"<h2>{next(num)}. ", body)
    return ("<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>"
            f"<title>{html.escape(m['name'])} — пиростарт</title><style>{CSS}</style></head><body>" + body + "</body></html>")


def write_pyro_report(r: dict, path) -> str:
    Path(path).write_text(build_pyro_html(r), encoding="utf-8")
    plots.plt.close("all")
    return str(path)


def write_pyro_csv(r: dict, outdir) -> list[str]:
    import csv
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    h = r["nominal"]["history"]
    p = out / "nominal_history.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(h))
        w.writerows(zip(*h.values()))
    files.append(str(p))
    p = out / "motor_curves.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["T_C", "t_s", "F_N", "p_MPa"])
        for T, c in r["motor"]["curves"].items():
            for i, t in enumerate(c["t"]):
                w.writerow([T, t, c["F"][i], c["p_MPa"][i] if c["p_MPa"] else ""])
    files.append(str(p))
    p = out / "monte_carlo.csv"
    rows = r["monte_carlo"]["rows"]
    if rows:
        with p.open("w", newline="", encoding="utf-8") as f:
            keys = [k for k in rows[0] if k != "failed"]
            w = csv.writer(f)
            w.writerow(keys + ["failed"])
            for x in rows:
                w.writerow([x[k] for k in keys] + ["; ".join(x["failed"])])
        files.append(str(p))
    return files
