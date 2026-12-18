"""Графики для отчёта (matplotlib, backend Agg). Каждая функция возвращает Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = ["#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#ed4a7b", "#13a4b4", "#6c8893"]
CFG_RU = {"clean": "крейсерская", "takeoff": "взлётная", "landing": "посадочная"}

plt.rcParams.update({
    "figure.figsize": (7.2, 4.2), "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.prop_cycle": matplotlib.cycler(color=C), "legend.frameon": False,
})


def _fig(title):
    fig, ax = plt.subplots()
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    return fig, ax


def airfoil_cp(r):
    a = r["airfoil"]["cp_alpha4"]
    x, cp, up = np.array(a["x"]), np.array(a["cp"]), np.array(a["upper"], bool)
    fig, ax = _fig(f"NACA {r['airfoil']['code']}: распределение Cp, α = 4° (панельный метод)")
    ax.plot(x[up], cp[up], label="верхняя поверхность")
    ax.plot(x[~up], cp[~up], label="нижняя поверхность")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.legend()
    ax.text(0.98, 0.05, f"cl = {a['cl']:.3f}\ncm¼ = {a['cm_c4']:.3f}\nM_крит = {a['mach_crit']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom")
    return fig


def drag_polar(r):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.8))
    for i, (cfg, p) in enumerate(r["aero"]["polars"].items()):
        cl, cd = np.array(p["CL"]), np.array(p["CD"])
        ax1.plot(cd, cl, color=C[i], label=CFG_RU[cfg])
        ax2.plot(cl, cl / cd, color=C[i], label=CFG_RU[cfg])
    ax1.set_xlabel("CD")
    ax1.set_ylabel("CL")
    ax1.set_title("Поляры самолёта", loc="left", fontsize=10, fontweight="bold")
    ax2.set_xlabel("CL")
    ax2.set_ylabel("K = CL/CD")
    ax2.set_title("Аэродинамическое качество", loc="left", fontsize=10, fontweight="bold")
    ax1.legend()
    fig.tight_layout()
    return fig


def drag_rise(r):
    d = r["aero"]["drag_rise"]
    fig, ax = _fig("Волновой кризис: CD(M) при CL = 0.4")
    ax.plot([x["mach"] for x in d], [x["CD"] for x in d])
    ax.axvline(r["aero"]["mach_dd_at_cl_0.4"], color=C[1], ls="--", label="M_DD (Корн)")
    ax.set_xlabel("M")
    ax.set_ylabel("CD")
    ax.legend()
    return fig


def lift_curves(r):
    fig, ax = _fig("Кривые подъёмной силы и сваливание")
    for i, (cfg, d) in enumerate(r["stall"]["lift_curves"].items()):
        ax.plot(d["alpha_deg"], d["CL"], color=C[i], label=CFG_RU[cfg])
        k = int(np.argmax(d["CL"]))
        ax.plot(d["alpha_deg"][k], d["CL"][k], "o", color=C[i])
    ax.set_xlabel("α фюзеляжа, °")
    ax.set_ylabel("CL")
    ax.legend()
    return fig


def spanwise_stall(r):
    s = r["stall"]["spanwise"]
    cs = r["stall"]["critical_section"]
    fig, ax = _fig(f"Начало срыва по размаху (VLM): {cs['pattern']}, α = {cs['alpha_onset_deg']:.1f}°")
    ax.plot(s["y_m"], s["cl"], label="местный cl при начале срыва")
    ax.plot(s["y_m"], s["clmax_local"], "--", label="cl_max сечения")
    ax.axvline(cs["y_onset_m"], color=C[4], ls=":", label="точка начала срыва")
    ax.set_xlabel("y, м")
    ax.set_ylabel("cl")
    ax.legend()
    return fig


def thrust_curves(r):
    fig, ax = _fig("Потребная и располагаемая тяга (MTOW)")
    for i, t in enumerate(r["performance"]["thrust_curves"]):
        ax.plot(t["V_kt"], np.array(t["drag_N"]) / 1e3, color=C[i], label=f"потребная, H={t['h_m']:.0f} м")
        ax.plot(t["V_kt"], np.array(t["thrust_N"]) / 1e3, color=C[i], ls="--",
                label=f"располагаемая, H={t['h_m']:.0f} м")
    ax.set_xlabel("V истинная, kt")
    ax.set_ylabel("Тяга, кН")
    ax.legend(fontsize=7)
    return fig


def envelope(r):
    env = r["performance"]["envelope"]
    fig, ax = _fig("Область возможных режимов полёта (MTOW)")
    h = [e["h_m"] for e in env]
    ax.plot([e["vmin_kt"] for e in env], h, label="V min (сваливание/тяга)")
    ax.plot([e["vmax_kt"] for e in env], h, label="V max (тяга, VMO/MMO)")
    ax.plot([e["vs_kt"] for e in env], h, ":", label="V сваливания 1g")
    ax.fill_betweenx(h, [e["vmin_kt"] for e in env], [e["vmax_kt"] for e in env], alpha=0.12)
    ax.set_xlabel("V истинная, kt")
    ax.set_ylabel("H, м")
    ax.legend()
    return fig


def climb(r):
    c = r["performance"]["climb"]
    p = c["profile"]
    fig, ax = _fig("Скороподъёмность и время набора")
    ax.plot([x["roc_fpm"] for x in p], [x["h_m"] for x in p], label="Vy max, фут/мин")
    ax2 = ax.twiny()
    ax2.plot([x["time_min"] for x in p], [x["h_m"] for x in p], color=C[1], label="время, мин")
    ax2.set_xlabel("время набора, мин", color=C[1])
    ax.axhline(c["ceiling_service_m"], color=C[4], ls="--", label="практический потолок")
    ax.set_xlabel("Vy, фут/мин")
    ax.set_ylabel("H, м")
    ax.legend(loc="center right")
    return fig


def payload_range(r):
    pr = r["performance"]["payload_range"]
    fig, ax = _fig("Диаграмма «нагрузка — дальность»")
    ax.plot([p["range_km"] for p in pr], [p["payload_kg"] for p in pr], "-o")
    for p in pr:
        ax.annotate(p["point"], (p["range_km"], p["payload_kg"]), textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("Дальность, км")
    ax.set_ylabel("Коммерческая нагрузка, кг")
    return fig


def vn(r):
    v = r["loads"]
    m = v["manoeuvre"]
    fig, ax = _fig(f"Диаграмма V-n ({v['certification']}), MTOW, H = 0")
    ax.plot(m["V_kt"], m["n_pos"], color=C[0], label="манёвренная")
    ax.plot(m["V_kt"], m["n_neg"], color=C[0])
    vd = v["speeds_kt"]["VD"]
    ax.plot([vd, vd], [m["n_neg"][-1], m["n_pos"][-1]], color=C[0])
    for i, (k, g) in enumerate(v["gust_lines"].items()):
        ax.plot(g["V_kt"], g["n_pos"], ls="--", color=C[1 + i], label=f"порыв {g['Ude_ms']:.1f} м/с ({k})")
        ax.plot(g["V_kt"], g["n_neg"], ls="--", color=C[1 + i])
    for k in ("VS1", "VA", "VC", "VD"):
        ax.axvline(v["speeds_kt"][k], color="#999", lw=0.6)
        ax.text(v["speeds_kt"][k] + 2, v["n_limit_neg"] - 0.25, k, fontsize=7, ha="left", color="#666")
    ax.set_xlabel("V EAS, kt")
    ax.set_ylabel("n")
    ax.legend(fontsize=7, loc="lower left")
    return fig


def wing_structure(r):
    st = r["structures"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for i, c in enumerate(st["cases"]):
        y = c["y_m"]
        axs[0, 0].plot(y, np.array(c["bending_Nm"]) / 1e3, color=C[i], label=c["name"])
        axs[0, 1].plot(y, np.array(c["deflection_m"]) * 1e3, color=C[i])
        axs[1, 0].plot(y, c["von_mises_MPa"], color=C[i])
        axs[1, 1].plot(y[:-1], np.clip(c["ms_ultimate"][:-1], -1, 5), color=C[i],
                       label="разрушение" if i == 0 else None)
        axs[1, 1].plot(y[:-1], np.clip(c["ms_buckling"][:-1], -1, 5), color=C[i], ls=":",
                       label="местная устойчивость" if i == 0 else None)
    axs[0, 0].set_title("Изгибающий момент, кН·м", loc="left", fontsize=9)
    axs[0, 1].set_title("Прогиб, мм", loc="left", fontsize=9)
    axs[1, 0].set_title("Напряжения Мизеса (эксплуат.), МПа", loc="left", fontsize=9)
    axs[1, 1].set_title("Запасы прочности", loc="left", fontsize=9)
    axs[1, 1].axhline(0, color="red", lw=0.8)
    axs[0, 0].legend(fontsize=7)
    axs[1, 1].legend(fontsize=6)
    for a in axs.flat:
        a.set_xlabel("y, м", fontsize=8)
    fig.tight_layout()
    return fig


def modes(r):
    st = r["structures"]
    y = st["section"]["y_m"]
    fig, ax = _fig("Собственные формы колебаний крыла (МКЭ)")
    for i, m in enumerate(st["modes"][:4]):
        data = m["w"] if m["type"] == "изгиб" else m["phi"]
        ax.plot(y, data, color=C[i], label=f"{i + 1}: {m['type']}, {m['freq_hz']:.2f} Гц")
    ax.set_xlabel("y, м")
    ax.set_ylabel("нормированная форма")
    ax.legend()
    return fig


def economics(r):
    e = r["economics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.8))
    sh = e["sensitivity_hours"]
    ax1.plot([s["annual_hours"] for s in sh], [s["cost_per_hour"] for s in sh], "-o")
    ax1.set_xlabel("Налёт, ч/год")
    ax1.set_ylabel(f"Стоимость часа, {e['currency']}")
    ax1.set_title("Стоимость лётного часа", loc="left", fontsize=10, fontweight="bold")
    fl = np.cumsum(e["operator"]["cash_flows"])
    fo = np.cumsum(e["charter"]["cash_flows"])
    ax2.plot(range(len(fl)), fl / 1e6, "-o", label="чартерный оператор")
    ax2.plot(range(len(fo)), fo / 1e6, "-s", label="владелец + чартер")
    ax2.axhline(0, color="#999", lw=0.8)
    ax2.set_xlabel("Год")
    ax2.set_ylabel(f"Накопл. денежный поток, млн {e['currency']}")
    ax2.set_title("Денежные потоки", loc="left", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    return fig


ALL = [("airfoil", airfoil_cp), ("aero", drag_polar), ("aero", drag_rise), ("stall", lift_curves),
       ("stall", spanwise_stall), ("performance", thrust_curves), ("performance", envelope),
       ("performance", climb), ("performance", payload_range), ("loads", vn),
       ("structures", wing_structure), ("structures", modes), ("economics", economics)]
