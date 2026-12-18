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


def fig_lateral(r):
    cw = r["crosswind"]
    case = next((x for x in cw["cases"] if "history" in x), None)
    if case is None:
        return None
    h = case["history"]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    fig.suptitle(f"Боковое движение при боковом ветре {case['crosswind_ms']:.0f} м/с", x=0.02, ha="left",
                 fontsize=10, fontweight="bold")
    axs[0].plot(h["t"], h["phi"], label="γ (крен), °")
    axs[0].plot(h["t"], h["beta"], label="β (скольжение), °")
    axs[0].plot(h["t"], h["psi"], label="ψ (курс), °")
    lim = r["input"]["requirements"]["max_sideslip_deg"]
    axs[0].axhline(lim, color="red", lw=0.8, ls="--")
    axs[0].axhline(-lim, color="red", lw=0.8, ls="--")
    axs[0].set_ylim(-3 * lim, 3 * lim)
    axs[0].set_xlabel("t, с")
    axs[0].legend(fontsize=7)
    axs[1].plot(h["t"], h["y"], label="боковое смещение, м")
    axs[1].plot(h["t"], h["da"], label="δэ, °")
    axs[1].plot(h["t"], h["dr"], label="δн, °")
    axs[1].set_xlabel("t, с")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_engine(r):
    e = r["engine"]
    fig, ax = _fig("Маршевый двигатель: располагаемая тяга по скорости")
    c = np.array(e["thrust_curve"])
    ax.plot(c[:, 0], c[:, 1], lw=2.2, color=C[0], label="расчётная площадка")
    for i, x in enumerate(r["sites"]):
        c = np.array(x["engine_curve"])
        ax.plot(c[:, 0], c[:, 1], lw=1, ls="--", color=C[(i + 1) % len(C)],
                label=f"H = {x['altitude_m']:.0f} м, {x['air_T_C']:.0f} °C")
    n = r["nominal"]
    for v, lab in ((n["exit"]["V_kt"] * KT, "сход"), (n["burnout"]["V_kt"] * KT, "выгорание")):
        ax.axvline(v, color="#999", lw=0.8, ls=":")
        ax.text(v, ax.get_ylim()[1] * 0.97, " " + lab, fontsize=7, va="top")
    ax.set_xlabel("V, м/с")
    ax.set_ylabel("Тяга, Н")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    return fig


def fig_separation(r):
    ck = r["checks"]
    a = r["input"]["aircraft"]
    mo = r["input"]["motor"]
    fig, ax = _fig("Струя ускорителя и отделение корпуса (связанные оси самолёта)")
    ax.plot([0], [0], "k+", ms=10, label="ЦМ")
    ax.plot([a["tail_x_m"] - a["tail_chord_m"] / 2, a["tail_x_m"] + a["tail_chord_m"] / 2],
            [a["tail_z_m"]] * 2, color="k", lw=4, label="ГО")
    ang = np.radians(mo["angle_deg"])
    xc, zc, L = mo["x_from_cg_m"], mo["z_from_cg_m"], mo["case_length_m"]
    ax.plot([xc - L / 2 * np.cos(ang), xc + L / 2 * np.cos(ang)], [zc - L / 2 * np.sin(ang), zc + L / 2 * np.sin(ang)],
            color="#6c8893", lw=6, solid_capstyle="butt", label="ускоритель")
    e = r["engine"]
    if e["type"] == "piston":
        R = r["input"]["engine"]["prop_diameter_m"] / 2
        ax.plot([e["x_m"]] * 2, [e["z_m"] - R, e["z_m"] + R], color="#7a3fb0", lw=3, label="диск винта")
    pl = ck["plume"]
    if pl.get("applicable") or pl.get("prop", {}).get("applicable"):
        s_ = max(pl.get("axial_distance_m", 0.0) * 1.4, 1.0)
        tg = np.tan(np.radians(pl["half_angle_deg"]))
        ux, uz = -np.cos(ang), -np.sin(ang)
        nx_, nz_ = -uz, ux
        r0 = pl["nozzle_exit_d_m"] / 2
        for sg in (1, -1):
            ax.plot([pl["nozzle_x_m"] + sg * r0 * nx_, pl["nozzle_x_m"] + s_ * ux + sg * (r0 + s_ * tg) * nx_],
                    [pl["nozzle_z_m"] + sg * r0 * nz_, pl["nozzle_z_m"] + s_ * uz + sg * (r0 + s_ * tg) * nz_],
                    color="#e8743b", lw=1, ls="--", label="граница струи" if sg == 1 else None)
    sp = ck.get("separation")
    if sp:
        p = np.array(sp["path_body"])
        p = p[p[:, 1] >= a["tail_x_m"] - 1.0]
        ax.plot(p[:, 1], p[:, 2], color=C[0], lw=1.2, label="центр сброшенного корпуса")
    x0 = min(a["tail_x_m"], e.get("x_m") or 0.0) - 1.0
    ax.set_xlim(x0, 0.4)
    ax.set_ylim(-0.5 * (0.4 - x0), 0.25 * (0.4 - x0))
    ax.set_aspect("equal")
    ax.set_xlabel("x связ., м (+ вперёд)")
    ax.set_ylabel("z связ., м (+ вверх)")
    ax.legend(fontsize=7)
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
        ["Маршевый двигатель", html.escape(r["summary"]["Маршевый двигатель"])],
        ["Направляющая: длина, м / угол, °", f"{ln['rail_length_m']:.2f} / {ln['angle_deg']:.1f}"],
        ["Высота среза, м / трение / угол установки, °",
         f"{ln['height_m']:.2f} / {ln['friction']:.2f} / {ln['mount_incidence_deg']:.1f}"],
        ["Опоры от ЦМ (передняя / задняя), м", f"{ln['shoe_front_m']:+.2f} / {ln['shoe_rear_m']:+.2f}"],
        ["Ускорители: число / режим расчёта", f"{mo['count']} / {mo['mode']}"],
        ["Наклон оси / смещение линии тяги / перекос",
         f"{mo['angle_deg']:.1f}° / {1000 * mo['offset_m']:.1f} мм / {mo['misalignment_deg']:.2f}°"],
        ["Масса корпуса (одного), кг / задержка сброса, с", f"{mo['case_mass_kg']:.2f} / {mo['jettison_delay_s']:.2f}"],
        ["Ускорители по размаху, м / боковой перекос, °", f"{mo['y_spacing_m']:.2f} / {mo['misalignment_lat_deg']:.2f}"],
        ["Высота площадки, м / температура заряда, °C / встречный ветер, м/с",
         f"{env['altitude_m']:.0f} / {env['temperature_C']:.0f} / {env['headwind_ms']:.1f}"],
        ["Боковой ветер, м/с / температура воздуха, °C", f"{env['crosswind_ms']:.1f} / "
         + ("по МСА" if env["air_temperature_C"] is None else f"{env['air_temperature_C']:.0f}")],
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
                 ["Прогрессивность (Fкон/Fнач)", mn["progressivity"]],
                 ["Выход на режим / спад давления, мс",
                  f"{1000 * mn['ignition_rise_s']:.0f} / {1000 * mn['tail_off_s']:.0f}"],
                 ["Постоянная времени камеры, мс", mn["chamber_time_constant_ms"]],
                 ["Fканала/Fкр (эрозионное горение при < 2) / макс. плотность потока, кг/(м²·с)",
                  f"{mn['port_throat_ratio']:.1f} / {mn['port_mass_flux_max']:.0f}"]]
    s.append(_table(rows, ["Параметр", "Значение"]))
    s.append(_table([[x["T_C"], x["F_mean_N"], x["F_max_N"], x["burn_s"], x["impulse_Ns"],
                      "—" if x["pc_max_MPa"] is None else x["pc_max_MPa"]] for x in r["temperatures"]],
                    ["T заряда, °C", "F ср., Н", "F макс., Н", "Время, с", "Импульс, Н·с", "p макс., МПа"]))
    s.append(_img(fig_motor(r)))
    cs = r["checks"]["case_strength"]
    if cs:
        s.append("<h3>Прочность корпуса двигателя</h3>")
        s.append(_table([["Наружный диаметр / стенка, мм", f"{1000 * cs['D_m']:.0f} / {1000 * cs['wall_m']:.1f}"],
                         ["Предел прочности материала, МПа", cs["sigma_b_MPa"]],
                         ["Расчётное давление, МПа", f"{cs['p_design_MPa']:.2f} ({html.escape(cs['basis'])}"
                          + (", +3σ разброса тяги)" if "MEOP" not in cs["basis"] else ")")],
                         ["Окружное напряжение, МПа", cs["hoop_stress_MPa"]],
                         ["Разрушающее давление, МПа", cs["p_burst_MPa"]],
                         ["Коэффициент безопасности (треб.)", f"{cs['safety_factor']:.2f} ({cs['required_safety_factor']:.2f})"],
                         ["Потребная толщина стенки, мм", 1000 * cs["wall_required_m"]],
                         ["Не выше допустимого давления (MEOP)", "—" if cs["meop_ok"] is None else
                          ("да" if cs["meop_ok"] else "НЕТ")]],
                        ["Параметр", "Значение"]))

    e = r["engine"]
    if e["type"] == "piston":
        ei = inp["engine"]
        s.append("<h2>Маршевый двигатель (ДВС с воздушным винтом)</h2>")
        s.append(f"<p>Винт {'толкающий (за ЦМ)' if ei['placement'] == 'pusher' else 'тянущий (перед ЦМ)'}. "
                 "Мощность — по плотности воздуха (Гагг–Феррар"
                 f"{', с наддувом до ' + str(int(ei['critical_altitude_m'])) + ' м' if ei['supercharged'] else ''}), "
                 "тяга — по теории идеального винта от качества на месте к КПД в полёте. Двигатель на "
                 "взлётном режиме с начала движения.</p>")
        s.append(_table([
            ["Мощность взлётная / на площадке, кВт", f"{ei['power_kW']:.1f} / {e['power_kW']:.1f}"],
            ["Винт: диаметр, м / обороты, об/мин / вращение",
             f"{ei['prop_diameter_m']:.2f} / {ei['rpm']:.0f} / {'правое' if ei['rotation'] == 'right' else 'левое'}"],
            ["Окружная скорость / М конца лопасти", f"{e['tip_speed_ms']:.0f} м/с / {e.get('tip_mach', 0):.2f}"],
            ["Тяга на месте, Н (тяговооружённость)",
             f"{e['T_static_N']:.0f} ({e['T_static_N'] / (9.80665 * n['launch_mass_kg']):.2f})"],
            ["Положение диска от ЦМ: x / z, м", f"{e['x_m']:+.2f} / {e['z_m']:+.2f}"],
            ["Реактивный момент винта, Н·м", f"{e['torque_Nm']:.1f} (крен {'влево' if e['roll_moment_Nm'] < 0 else 'вправо'})"],
            ["Обдув рулей струёй винта: доля / Δq на месте, Па",
             f"{e['slipstream_coverage']:.2f} / {e['slipstream_dq_static_Pa']:.0f}"],
        ], ["Параметр", "Значение"]))
        s.append(_table([[x["altitude_m"], x["air_T_C"], x["engine_power_kW"], x["engine_T_static_N"]] for x in r["sites"]],
                        ["H, м", "t возд., °C", "Мощность, кВт", "Тяга на месте, Н"]))
        s.append(_img(fig_engine(r)))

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
    wl = r["wind_limits"]
    s.append(f"<p>Предельный ветер (все критерии выполнены): встречный {wl['headwind_allowed_ms']:.1f} м/с, попутный "
             f"{wl['tailwind_allowed_ms']:.1f} м/с, боковой {wl['crosswind_allowed_ms']:.1f} м/с. "
             f"<b>Ограничения для пуска</b> (−10 %, боковой — не более расчётного): встречный ≤ {wl['headwind_max_ms']:.1f}, "
             f"попутный ≤ {wl['tailwind_max_ms']:.1f}, боковой ≤ {wl['crosswind_max_ms']:.1f} м/с. При сильном встречном "
             "ветре растёт угол атаки на сходе, при попутном — падает воздушная скорость.</p>")

    cw = r["crosswind"]
    s.append("<h2>Боковое движение</h2>")
    s.append(f"<p>Допустимый боковой ветер: <b>{cw['allowed_ms']:.1f} м/с</b> (расчётный {cw['design_ms']:.0f} м/с). "
             "Направляющая не даёт самолёту развернуться по ветру, поэтому на сходе скольжение велико; после схода "
             "самолёт разворачивается против ветра (флюгерная устойчивость), автопилот удерживает крен и демпфирует "
             "рысканье. Скольжение проверяется на скорости выше VS.</p>")
    s.append(_table([[x["crosswind_ms"], x["sideslip_exit_deg"], x["sideslip_max_deg"], x["bank_max_deg"],
                      x["heading_max_deg"], x["y_end_m"], x["aileron_max_deg"], x["rudder_max_deg"], x["rail_lateral_N"],
                      "да" if x["ok"] else "НЕТ"] for x in cw["cases"]],
                    ["Ветер, м/с", "β схода, °", "β макс., °", "γ макс., °", "ψ макс., °", "Сдвиг, м", "δэ, °", "δн, °",
                     "Бок. нагрузка, Н", "Старт"]))
    fl = fig_lateral(r)
    if fl is not None:
        s.append(_img(fl))
    s.append("<h2>Отказные и нерасчётные случаи</h2><p>Справочно (в заключение не входят): последствия отказов "
             "для выбора мер — аварийного прекращения пуска, контроля воспламенения, зон безопасности.</p>")
    s.append(_table([[x["case"], x["V_burnout_over_VS"], x["min_height_m"], x["alpha_max_deg"], x["bank_max_deg"],
                      x["heading_max_deg"], "падение" if x["crashed"] else ("да" if x["ok"] else "НЕТ: " + ", ".join(x["failed"]))]
                     for x in r["failures"]],
                    ["Случай", "V/VS выгор.", "H мин, м", "α max, °", "γ max, °", "ψ max, °", "Старт"]))
    s.append("<h2>Условия площадки</h2><p>Высота и температура воздуха меняют плотность (скорость сваливания), "
             "заряд — при температуре воздуха, тяга — с учётом атмосферного давления.</p>")
    s.append(_table([[x["altitude_m"], x["air_T_C"], x["rho"], x["VS_kt"], x["V_burnout_over_VS"], x["n_x_max"],
                      x["alpha_max_deg"], "да" if x["ok"] else "НЕТ: " + ", ".join(x["failed"])] for x in r["sites"]],
                    ["H, м", "t возд., °C", "ρ, кг/м³", "VS, kt", "V/VS выгор.", "nx", "α max, °", "Старт"]))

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
    rl = r["checks"]["rail"]
    if rl:
        s.append("<h3>Прочность направляющей</h3><p>Консоль направляющей за опорой ПУ под максимальной реакцией "
                 "опоры самолёта (нормальной и боковой).</p>")
        s.append(_table([["Нагрузка на конце (норм. / бок.), Н", f"{rl['normal_N']:.0f} / {rl['lateral_N']:.0f}"],
                         ["Вылет консоли, м", rl["overhang_m"]], ["Изгибающий момент, Н·м", rl["moment_Nm"]],
                         ["Напряжение / допустимое, МПа", f"{rl['stress_MPa']:.0f} / {rl['allow_MPa']:.0f}"],
                         ["Запас прочности", rl["safety_factor"]], ["Прогиб конца, мм", rl["deflection_mm"]],
                         ["Угол поворота конца, ° (доп. 0.5)", rl["tip_slope_deg"]],
                         ["Выполнено", "да" if rl["ok"] else "НЕТ"]], ["Параметр", "Значение"]))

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
                 f"масса {d['mass_pct']} %, Cmα {d['Cm_alpha_pct']} %, встречный ветер {d['headwind_ms']} м/с, "
                 f"боковой ветер {d['crosswind_ms']} м/с (в пределах ограничений пуска по ветру), разнотяг "
                 f"{d['imbalance_pct']} %, температура "
                 f"заряда {d['temperature_C']} °C. Успешно: {mc['success']} — вероятность {mc['probability']:.3f}, "
                 f"нижняя граница с доверием 95 % — {mc['probability_low95']:.3f}.</p>")
        if mc["failure_modes"]:
            s.append(_table([[k, v] for k, v in sorted(mc["failure_modes"].items(), key=lambda kv: -kv[1])],
                            ["Нарушенный критерий", "Число пусков"]))
        names = {"V_burnout_over_VS": "V/VS к выгоранию", "n_x_max": "nx макс.", "alpha_max_deg": "α макс., °",
                 "min_height_m": "мин. высота, м", "theta_dev_deg": "Δθ, °", "bank_max_deg": "крен макс., °",
                 "sideslip_max_deg": "скольжение макс., °", "case_impact_x_m": "падение корпуса, м"}
        s.append(_table([[names[k], v["mean"], v["std"], v["min"], v["p01"], v["p99"], v["max"]]
                         for k, v in mc["stats"].items() if v],
                        ["Параметр", "Среднее", "σ", "Мин", "1 %", "99 %", "Макс"]))
        s.append(_img(fig_mc(r)))
    ck = r["checks"]
    s.append("<h2>Струя ускорителя и отделение корпуса" + (", воздушный винт" if r["engine"]["type"] == "piston" else "")
             + "</h2>")
    pl, sp, jz = ck["plume"], ck["separation"], ck["jet_zone"]
    rows = []
    if pl.get("applicable"):
        rows += [["Зазор от границы струи до ГО, м (треб.)", f"{pl['clearance_m']:.2f} ({pl['required_m']:.2f})"],
                 ["Диаметр среза сопла, мм / полуугол струи, °", f"{1000 * pl['nozzle_exit_d_m']:.0f} / {pl['half_angle_deg']:.0f}"]]
    else:
        rows.append(["Струя и оперение", pl.get("note", "")])
    pp = ck.get("propeller")
    if pl.get("prop"):
        q = pl["prop"]
        if q.get("applicable"):
            rows.append(["Зазор от границы струи до диска винта, м (треб.)",
                         f"{q['clearance_m']:.2f} ({q['required_m']:.2f})"])
        else:
            rows.append(["Струя и винт", q["note"]])
        rows.append(["Зазор от корпуса ускорителя до диска винта, м", q["booster_body_clearance_m"]])
    if pp:
        rc = pp["rail_clearance_m"]
        rows += [["Зазор винта до направляющей: в покое / мин. на старте, м",
                  f"{pp['static_rail_clearance_m']:.2f} / {'—' if rc is None else f'{rc:.2f}'}"
                  + ("" if rc is None else f" ({pp['rail_case']}, t = {pp['rail_t_s']:.2f} с)")],
                 ["Мин. высота конца лопасти над землёй, м", f"{pp['ground_clearance_m']:.2f} ({pp['ground_case']})"]]
    if sp and sp.get("prop"):
        rows.append(["Мин. зазор сброшенного корпуса до диска винта, м (треб.)",
                     f"{sp['prop']['min_clearance_m']:.2f} ({sp['prop']['required_m']:.2f})"])
    if sp:
        rows += [["Мин. зазор сброшенного корпуса до ГО, м (треб.)", f"{sp['min_clearance_m']:.2f} ({sp['required_m']:.2f})"],
                 ["Время после сброса, с", sp["t_min_s"]], ["Скорость отталкивания, м/с", sp["separation_speed_ms"]]]
    rows += [["Опасная зона струи за ПУ (u ≥ %.0f м/с), м" % jz["u_safe_ms"], f"{jz['length_m']:.0f} × {jz['width_m']:.0f}"],
             ["Наклон струи к горизонту, ° / попадание на грунт, м за ПУ",
              f"{jz['jet_down_angle_deg']:.0f} / {jz['ground_impingement_m']:.1f}"]]
    s.append(_table(rows, ["Параметр", "Значение"]))
    s.append(f"<p>{html.escape(jz['note'])}</p>")
    s.append(_img(fig_separation(r)))
    if r.get("safety_zone"):
        z = r["safety_zone"]
        s.append("<h2>Зона безопасности</h2>")
        s.append(f"<p>Дальность падения сброшенного корпуса ускорителя: {z['case_impact_min_m']:.0f}…"
                 f"{z['case_impact_max_m']:.0f} м от пусковой установки по направлению пуска. Рекомендуемая "
                 f"запретная зона: <b>{z['recommended_zone_m']:.0f} м</b> ({html.escape(z['note'])}). "
                 f"За ПУ — зона действия струи {ck['jet_zone']['length_m']:.0f} м. Разлёт при аварийном пуске "
                 "определяйте по документации на ускоритель.</p>")
    s.append("<footer>Расчёт выполнен по модели продольного движения (3 степени свободы) с участками движения по "
             "направляющей и схода опор и линеаризованной модели бокового движения, нестационарной внутренней "
             "баллистикой порохового двигателя (без эрозионного горения) и полуэмпирической аэродинамикой. "
             "Струя оценена коническим приближением, корпус двигателя — как тонкостенная оболочка, направляющая — "
             "как консольная балка. Не учитываются упругость самолёта, газодинамическое воздействие струи на ПУ, "
             "взаимодействие струи с крылом. Результаты — для проектирования и подготовки "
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
