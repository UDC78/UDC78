"""Графики для отчёта (matplotlib, backend Agg). Каждая функция возвращает Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEG_RU = {"warmup_takeoff": "прогрев, взлёт", "climb": "набор высоты", "cruise": "крейсерский полёт",
          "loiter": "барражирование", "combat": "воздушный бой", "drop": "сброс нагрузки",
          "descent": "снижение", "landing": "посадка", "reserve": "резерв"}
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
    fig, ax = _fig(f"{r['airfoil'].get('name', r['airfoil']['code'])}: распределение Cp, α = 4° (панельный метод)")
    ax.plot(x[up], cp[up], label="верхняя поверхность")
    ax.plot(x[~up], cp[~up], label="нижняя поверхность")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.legend()
    ax.text(0.98, 0.05, f"cl = {a['cl']:.3f}\ncm¼ = {a['cm_c4']:.3f}\nM_крит = {a['mach_crit']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom")
    return fig


def airfoil_polars_fig(shapes: list, polars: list, title: str = ""):
    """Как на airfoiltools: контур профиля(ей) и поляры Cl(α), Cl(Cd), Cl/Cd(α), Cm(α).
    shapes — [(подпись, x, yu, yl)], polars — словари viscous_polar с ключом label."""
    fig = plt.figure(figsize=(10.0, 8.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.55, 1, 1])
    ax0 = fig.add_subplot(gs[0, :])
    for i, (lab, x, yu, yl) in enumerate(shapes):
        col = C[i % len(C)]
        ax0.plot(x, yu, color=col, lw=1.3, label=lab)
        ax0.plot(x, yl, color=col, lw=1.3)
        ax0.plot(x, 0.5 * (np.asarray(yu) + np.asarray(yl)), color=col, lw=0.7, ls="--")
    ax0.set_aspect("equal")
    ax0.set_xlim(-0.02, 1.02)
    ax0.set_title(title or "Профиль", loc="left", fontsize=10, fontweight="bold")
    if len(shapes) > 1:
        ax0.legend(fontsize=7, loc="upper right")
    axs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]
    for j, p in enumerate(polars):
        col = C[j % len(C)]
        al, cl, cd, cm = (np.array(p[k]) for k in ("alpha_deg", "cl", "cd", "cm"))
        good = np.array(p["confidence"]) >= 0.5
        lab = p.get("label", f"Re = {p['re']:.0f}")

        def plot(ax, xx, yy):
            ax.plot(xx, yy, color=col, lw=1.2, label=lab)
            if (~good).any():
                ax.plot(np.where(good, np.nan, xx), np.where(good, np.nan, yy), color=col, lw=0, marker=".", ms=3)
        plot(axs[0], al, cl)
        plot(axs[1], cd, cl)
        plot(axs[2], al, cl / cd)
        plot(axs[3], al, cm)
    for ax, (xl, yl) in zip(axs, (("α, °", "Cl"), ("Cd", "Cl"), ("α, °", "Cl/Cd"), ("α, °", "Cm ¼"))):
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    axs[1].set_xlim(0, min(0.06, max(max(p["cd"]) for p in polars) * 1.05))
    axs[0].legend(fontsize=7, loc="lower right")
    fig.text(0.01, 0.005, "Вязкие поляры: NeuralFoil (нейросеть, обученная на XFOIL), Ncrit = "
             f"{polars[0].get('n_crit', 9):g}; точки — достоверность < 0.5", fontsize=7, color="#666")
    fig.tight_layout()
    return fig


def airfoil_viscous(r):
    a = r["airfoil"]
    sh = a["shape"]
    return airfoil_polars_fig([(a["name"], sh["x"], sh["yu"], sh["yl"])], a["viscous"],
                              f"{a['name']} — {a['title']}")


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


def _cp_norm(vals):
    from matplotlib.colors import TwoSlopeNorm
    lo = min(float(np.percentile(vals, 2)), -0.2)
    hi = max(float(np.percentile(vals, 99.7)), 0.2)
    return TwoSlopeNorm(0.0, lo, hi)


def pressure_map(r):
    from matplotlib.collections import PolyCollection
    fl = r["flow"]
    F = np.array(fl["faces"], dtype=float)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9))
    norm = _cp_norm(F[:, 8])
    cmap = plt.get_cmap("RdBu_r")
    for ax, (title, sgn) in zip(axs, (("верхняя поверхность (вид сверху)", 1), ("нижняя поверхность (вид снизу)", -1))):
        sel = F[F[:, 7] * sgn > 0.05]
        sel = sel[np.argsort(sgn * sel[:, 6])]
        polys = np.stack([sel[:, 0:3], sel[:, 3:6]], -1)
        if sgn < 0:
            polys[:, :, 1] *= -1
        pc = PolyCollection(polys, array=sel[:, 8], cmap=cmap, norm=norm, edgecolors="face", linewidths=0.2)
        ax.add_collection(pc)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.invert_yaxis() if sgn > 0 else None
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("x, м", fontsize=8)
        ax.grid(False)
    cb = fig.colorbar(pc, ax=axs, shrink=0.8, pad=0.02)
    cb.set_label("Cp")
    fig.suptitle(f"Распределение давления Cp: α = {fl['alpha_deg']:.1f}°, M = {fl['mach']:.2f}, "
                 f"CL = {fl['CL_lattice']:.3f}", x=0.02, ha="left", fontsize=10, fontweight="bold")
    return fig


def spanwise_load(r):
    fl = r["flow"]
    fig, ax = _fig("Распределение местного cl по размаху (вихревая решётка крыло + ГО)")
    for i, (k, lab) in enumerate((("wing", "крыло"), ("htail", "ГО"))):
        st = fl["strips"][k]
        ax.plot(st["y"], st["cl"], color=C[i], label=lab)
    ax.set_xlabel("y, м")
    ax.set_ylabel("cl")
    ax.legend()
    return fig


def airfoil_flow(r):
    af = r["flow"]["airfoil_field"]
    x, y = np.array(af["x"]), np.array(af["y"])
    U, V, CP = (np.array(af[k], dtype=float) for k in ("u", "v", "cp"))
    fig, ax = _fig(f"Линии тока и Cp: NACA {af['code']}, сечение 0.4·b/2, α = {af['alpha_deg']:.1f}°, "
                   f"cl = {af['cl']:.2f}")
    lo = max(float(np.nanpercentile(CP, 0.5)), -2.0)
    lv = np.linspace(lo, 1.0, 31)
    from matplotlib.colors import TwoSlopeNorm
    cs = ax.contourf(x, y, np.clip(CP, lo, 1), levels=lv, cmap="RdBu_r", norm=TwoSlopeNorm(0, lo, 1))
    seeds = np.column_stack([np.full(24, x[0] + 0.01), np.linspace(y[0] + 0.02, y[-1] - 0.02, 24)])
    ax.streamplot(x, y, np.nan_to_num(U), np.nan_to_num(V), start_points=seeds, density=4, color="k",
                  linewidth=0.6, arrowsize=0.6, broken_streamlines=False)
    ax.fill(af["xn"], af["yn"], color="#555", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.grid(False)
    fig.colorbar(cs, ax=ax, shrink=0.8, label="Cp (несжимаемый)", format="%.1f")
    ax.set_xlabel("x/c")
    return fig


def engine_deck(r):
    pr = r["propulsion"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.8))
    for ls, (st, rows) in zip(("-", "--"), pr["decks"].items()):
        alts = sorted({x["h_m"] for x in rows})
        for i, h in enumerate(alts):
            rr = [x for x in rows if x["h_m"] == h]
            m = [x["mach"] for x in rr]
            axs[0].plot(m, [x["thrust_N"] / 1e3 for x in rr], ls, color=C[i % len(C)],
                        label=f"{h / 1000:.0f} км" if st == "max" else None)
            if rr[0]["tsfc"] is not None:
                axs[1].plot(m, [x["tsfc"] for x in rr], ls, color=C[i % len(C)])
    axs[0].set_title("Тяга силовой установки, кН", loc="left", fontsize=9)
    axs[1].set_title("Удельный расход, кг/(даН·ч)" if pr["type"] != "propeller" else "—", loc="left", fontsize=9)
    for a in axs:
        a.set_xlabel("M")
    axs[0].legend(fontsize=7, title="— форсаж, -- макс. бесфорс." if len(pr["decks"]) > 1 else None,
                  title_fontsize=7)
    fig.tight_layout()
    return fig


def ps_map(r):
    mv = r["maneuver"]
    fig, ax = _fig(f"Энергетическая манёвренность: Ps, м/с (n = 1, масса {mv['mass_kg']:.0f} кг)")
    pm = mv["ps_map_1g"]
    M, H = np.meshgrid(pm["mach"], np.array(pm["h_m"]) / 1000)
    P = np.array(pm["ps"], dtype=float)
    lv = [0, 25, 50, 100, 150, 200, 250, 300]
    cs = ax.contour(M, H, P, levels=lv, cmap="viridis")
    ax.clabel(cs, fontsize=7, fmt="%d")
    if "ps_map_ng" in mv:
        pn = mv["ps_map_ng"]
        Mn, Hn = np.meshgrid(pn["mach"], np.array(pn["h_m"]) / 1000)
        cs2 = ax.contour(Mn, Hn, np.array(pn["ps"], dtype=float), levels=[0], colors=[C[4]], linestyles="--")
        ax.clabel(cs2, fontsize=7, fmt=f"Ps=0 при n={pn['n']:.0f}")
    ru = mv.get("rutowski") or {}
    if ru.get("path"):
        ax.plot([p_["mach"] for p_ in ru["path"]], [p_["h_m"] / 1000 for p_ in ru["path"]], color=C[1], lw=2,
                label="траектория мин. времени набора (Рутовски)")
        ax.legend(fontsize=7, loc="upper left")
    ax.set_xlabel("M")
    ax.set_ylabel("H, км")
    return fig


def doghouse(r):
    mv = r["maneuver"]
    d = mv["doghouse"]
    fig, ax = _fig(f"Диаграмма манёвренности (doghouse), H = {d['h_m']:.0f} м")
    M = np.array(d["mach"])
    ng = np.array(d["n_grid"])
    MM, NN = np.meshgrid(M, ng)
    R = np.array(d["rate_grid"], dtype=float)
    PS = np.array(d["ps_grid"], dtype=float)
    cs = ax.contour(MM, np.where(np.isnan(R), np.nan, R), PS, levels=[-200, -100, -50, 0, 50, 100, 150],
                    cmap="coolwarm_r", linewidths=0.8)
    ax.clabel(cs, fontsize=6, fmt="Ps=%d")
    ax.plot(M, d["instantaneous_rate_deg_s"], color=C[0], lw=2, label="предельная (CLmax / n_max)")
    ax.plot(M, d["sustained_rate_deg_s"], color=C[2], lw=2, label="установившаяся (Ps = 0), форсаж")
    if "doghouse_mil" in mv:
        ax.plot(M, mv["doghouse_mil"]["sustained_rate_deg_s"], color=C[2], ls="--", label="установившаяся, бесфорс.")
    ax.axvline(d["corner_mach"], color="#999", lw=0.7)
    ax.text(d["corner_mach"], 1, f" угловая {d['corner_speed_kt']:.0f} kt", fontsize=7, color="#666")
    ax.set_xlabel("M")
    ax.set_ylabel("Угловая скорость разворота, °/с")
    ax.set_ylim(0, max(np.nanmax(np.array(d["instantaneous_rate_deg_s"], dtype=float)) * 1.15, 5))
    ax.legend(fontsize=7)
    return fig


def constraint(r):
    c = r["design"]["constraint"]
    fig, ax = _fig("Диаграмма ограничений (T/W – W/S)")
    ws = np.array(c["ws_Nm2"])
    for i, cv in enumerate(c["curves"]):
        if cv["kind"] == "tw":
            ax.plot(ws, cv["tw"], color=C[i % len(C)], label=cv["name"])
        else:
            ax.axvline(cv["ws_max"], color=C[i % len(C)], ls="--", label=cv["name"])
    ax.fill_between(ws, 0, c["envelope_tw"], color="#c62828", alpha=0.06)
    dp, op = c["design_point"], c["optimum"]
    ax.plot(dp["ws"], dp["tw"], "k*", ms=12, label="проект")
    if op:
        ax.plot(op["ws"], op["tw"], "o", mfc="none", mec="k", label="мин. T/W")
    ax.set_xlabel("W/S, Н/м²")
    ax.set_ylabel("T/W (на взлёте)")
    ax.set_ylim(0, max(1.6 * dp["tw"], 0.3))
    ax.legend(fontsize=6, loc="upper left")
    return fig


def mission(r):
    ms = r["design"]["mission"]
    fig, ax = _fig(f"Профиль задачи «{ms['name']}»: расход топлива по этапам")
    seg = ms["segments"]
    ax.barh(range(len(seg)), [x["fuel_kg"] for x in seg], color=C[0])
    ax.set_yticks(range(len(seg)), [f"{i + 1}. {SEG_RU.get(x['segment'], x['segment'])}"
                                    for i, x in enumerate(seg)], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Топливо, кг")
    return fig


def weights(r):
    w = r["design"]["weights"]
    comp = sorted(w["components_kg"].items(), key=lambda kv: -kv[1])
    fig, ax = _fig(f"Массовая сводка (Raymer, класс II, {w['method']})")
    ax.barh(range(len(comp)), [v for _, v in comp], color=C[2])
    from .report import RU  # отложенный импорт: report импортирует plots
    ax.set_yticks(range(len(comp)), [RU.get(k, k) for k, _ in comp], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("кг")
    return fig


def flutter_vg(r):
    fl = r["flutter"]
    keys = list(fl["cases"].keys())
    fig, axs = plt.subplots(2, len(keys), figsize=(7.2, 5.2), squeeze=False)
    fmax = 1.5 * max(fl["modal_freqs_hz"])
    for j, k in enumerate(keys):
        for i, cv in enumerate(fl["cases"][k]["curves"]):
            v = np.array(cv["V_eas_kt"], dtype=float)
            g = np.array(cv["g"], dtype=float)
            f = np.array(cv["f_hz"], dtype=float)
            jump = np.r_[False, np.abs(np.diff(g)) > 0.1]      # разрывы при смене ветвей k-метода
            g[jump | (g < -0.6)] = np.nan
            f[jump | (f > fmax)] = np.nan
            axs[0, j].plot(v, g, color=C[i % len(C)], label=f"тон {cv['mode']}")
            axs[1, j].plot(v, f, color=C[i % len(C)])
        axs[0, j].axhline(0, color="#999", lw=0.7)
        axs[0, j].axhline(fl["structural_damping"], color="red", lw=0.7, ls=":")
        axs[0, j].axvline(fl["required_eas_kt"], color="red", lw=0.7, ls="--")
        axs[0, j].set_ylim(-0.5, 0.2)
        axs[0, j].set_title(f"V-g, {k}", loc="left", fontsize=9)
        axs[1, j].set_title("V-f, Гц", loc="left", fontsize=9)
        axs[1, j].set_xlabel("V EAS, kt", fontsize=8)
        top = 1.6 * fl["required_eas_kt"]
        axs[0, j].set_xlim(0, top)
        axs[1, j].set_xlim(0, top)
        axs[1, j].set_ylim(0, fmax)
    axs[0, 0].legend(fontsize=6)
    fig.tight_layout()
    return fig


def crack(r):
    cr = r["fatigue"]["crack"]
    fig, ax = _fig("Рост трещины (закон Пэриса), нижняя панель крыла у корня")
    ax.plot([x["hours"] for x in cr["curve"]], [x["a_mm"] for x in cr["curve"]], color=C[4])
    ax.axhline(cr["a_crit_mm"], color="red", ls="--", lw=0.8, label="критическая длина")
    ax.axvline(cr["inspection_interval_h"], color="#999", ls=":", label="интервал осмотров")
    ax.set_xlabel("Налёт, ч")
    ax.set_ylabel("Длина трещины, мм")
    ax.legend(fontsize=7)
    return fig


def dyn_responses(r):
    conds = r["dynamics"]["conditions"]
    fig, axs = plt.subplots(len(conds), 2, figsize=(7.2, 2.3 * len(conds)), squeeze=False)
    for i, c in enumerate(conds):
        rs = c["responses"]
        o = rs["elevator_open"]
        axs[i, 0].plot(o["t"], o["alpha_deg"], color=C[0], label="α, без САУ")
        if "elevator_sas" in rs:
            sa = rs["elevator_sas"]
            axs[i, 0].plot(sa["t"], sa["alpha_deg"], color=C[2], label="α, с САУ")
        axs[i, 0].plot(o["t"], o["q_deg_s"], color=C[1], ls=":", label="q, без САУ")
        axs[i, 0].set_title(f"{c['name']}: ступенька δв = −1°", loc="left", fontsize=8)
        lo = max(-25, np.nanmin(np.array(o["alpha_deg"] + o["q_deg_s"], dtype=float)))
        hi = min(25, np.nanmax(np.array(o["alpha_deg"] + o["q_deg_s"], dtype=float)))
        axs[i, 0].set_ylim(lo - 0.5, hi + 0.5)
        a = rs["aileron"]
        axs[i, 1].plot(a["t"], a["p_deg_s"], color=C[3], label="p, °/с")
        axs[i, 1].plot(a["t"], a["phi_deg"], color=C[5], label="γ, °")
        rd = rs["rudder"]
        axs[i, 1].plot(rd["t"], rd["beta_deg"], color=C[4], ls="--", label="β (импульс руля напр.)")
        axs[i, 1].set_title("импульс элеронов / руля направления 5°, 1 с", loc="left", fontsize=8)
        if i == 0:
            axs[i, 0].legend(fontsize=6)
            axs[i, 1].legend(fontsize=6)
    for a_ in axs[-1]:
        a_.set_xlabel("t, с", fontsize=8)
    fig.tight_layout()
    return fig


def roots(r):
    conds = r["dynamics"]["conditions"]
    fig, ax = _fig("Корни характеристического уравнения (о — без САУ, × — с САУ/демпфером)")
    for i, c in enumerate(conds):
        ev = np.array(c["longitudinal"]["eigenvalues"] + c["lateral"]["eigenvalues"], dtype=float)
        ax.plot(ev[:, 0], ev[:, 1], "o", mfc="none", color=C[i], label=c["name"])
        cl = []
        if "sas" in c:
            cl += c["sas"]["closed_loop"]["eigenvalues"]
        if "yaw_damper" in c:
            cl += c["yaw_damper"]["closed_loop"]["eigenvalues"]
        if cl:
            cl = np.array(cl, dtype=float)
            ax.plot(cl[:, 0], cl[:, 1], "x", color=C[i])
    ax.axvline(0, color="red", lw=0.7)
    ax.set_xlabel("Re, 1/с")
    ax.set_ylabel("Im, рад/с")
    ax.legend(fontsize=7)
    return fig


def departure(r):
    conds = r["dynamics"]["conditions"]
    dp = conds[0]["departure"]
    fig, ax = _fig("Критерии сваливания в штопор (Weissman / Bihrle)")
    a = [x["alpha_deg"] for x in dp["rows"]]
    ax.plot(a, [x["Cnb_dyn"] for x in dp["rows"]], label="Cnβ,дин")
    ax.plot(a, [x["LCDP"] for x in dp["rows"]], label="LCDP")
    ax.axhline(0, color="red", lw=0.8)
    ax.axvline(dp["alpha_stall_deg"], color="#999", ls=":", label="α сваливания")
    ax.set_xlabel("α, °")
    ax.set_ylabel("1/рад")
    ax.legend(fontsize=7)
    return fig


def tail_study(r):
    st = r["tail"]["study"]
    rows = st["rows"]
    arm = [x["htail_arm_m"] for x in rows]
    boom = "boom_mass_kg" in rows[0]
    fig, ax = _fig("Выбор плеча оперения: запас устойчивости, V_ГО" + (", масса балок" if boom else ""))
    ax.plot(arm, [100 * x["static_margin_aft"] for x in rows], label="Запас (задн. центр.), % САХ")
    ax.plot(arm, [100 * x["VH"] for x in rows], label="V_ГО ×100")
    ax.axvline(r["tail"]["htail_arm_m"], color="#999", ls=":", label="текущее плечо")
    ax.axhline(5, color="red", lw=0.8, ls="--")
    ax.set_xlabel("Плечо ГО, м")
    if boom:
        ax2 = ax.twinx()
        ax2.plot(arm, [x["boom_mass_kg"] for x in rows], color=C[2], ls="--", label="Масса балок, кг")
        ax2.set_ylabel("Масса балок, кг", color=C[2])
        ax2.grid(False)
        ax2.legend(fontsize=7, loc="lower right")
    ax.legend(fontsize=7, loc="upper left")
    return fig


def prop_sizing(r):
    ps = r["prop_sizing"]
    rows = ps["rows"]
    D = np.array([x["diameter_m"] for x in rows])
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.4))
    fig.suptitle(f"Подбор диаметра винта ({ps['rpm']:.0f} об/мин): серое — ограничения не выполнены",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    bad = [not x["ok"] for x in rows]

    def mark(ax):
        for i, b in enumerate(bad):
            if b:
                lo = D[i] - (D[1] - D[0]) / 2
                ax.axvspan(lo, lo + (D[1] - D[0]), color="#999", alpha=0.18, lw=0)
        ax.axvline(ps["current"]["diameter_m"], color="#555", ls=":", lw=1, label="текущий")
        if ps.get("recommended_m"):
            ax.axvline(ps["recommended_m"], color=C[2], ls="--", lw=1.2, label="рекомендуемый")
        ax.set_xlabel("Диаметр винта, м")

    ax = axs[0, 0]
    ax.plot(D, [x["static_thrust_N"] for x in rows], label="Тяга на месте, Н")
    ax.set_ylabel("Тяга на месте, Н")
    ax2 = ax.twinx()
    ax2.plot(D, [x["roc_ms"] for x in rows], color=C[1], label="Vy у земли, м/с")
    ax2.set_ylabel("Vy, м/с", color=C[1])
    ax2.grid(False)
    mark(ax)
    ax.legend(fontsize=7, loc="upper left")
    ax2.legend(fontsize=7, loc="lower right")
    ax = axs[0, 1]
    ax.plot(D, [x["eta_cruise"] for x in rows], label="КПД винта в крейсере")
    ax.set_ylabel("КПД")
    ax2 = ax.twinx()
    ax2.plot(D, [np.nan if x["fuel_cruise_kg_h"] is None else x["fuel_cruise_kg_h"] for x in rows],
             color=C[1], label="Расход в крейсере, кг/ч")
    ax2.set_ylabel("кг/ч", color=C[1])
    ax2.grid(False)
    mark(ax)
    ax.legend(fontsize=7, loc="upper left")
    ax2.legend(fontsize=7, loc="lower right")
    ax = axs[1, 0]
    ax.plot(D, [x["tip_mach_static"] for x in rows], label="Mконца на месте")
    ax.plot(D, [x["tip_mach_cruise"] for x in rows], label="Mконца в крейсере")
    ax.axhline(0.85, color="red", lw=0.8, ls="--")
    ax.set_ylabel("Число Маха конца лопасти")
    mark(ax)
    ax.legend(fontsize=7)
    ax = axs[1, 1]
    plotted = False
    for key, lab, req in (("ground_clearance_m", "до земли", "ground_required_m"),
                          ("plume_clearance_m", "до струи ускорителя", "pyro_required_m"),
                          ("booster_body_clearance_m", "до корпуса ускорителя", "pyro_required_m"),
                          ("rail_clearance_m", "до направляющей", "pyro_required_m")):
        v = [np.nan if x.get(key) is None else x[key] for x in rows]
        if not np.all(np.isnan(v)):
            ax.plot(D, v, label=f"Зазор {lab}")
            plotted = True
    reqs = {x.get("ground_required_m") for x in rows} | {x.get("pyro_required_m") for x in rows}
    for q in reqs - {None}:
        ax.axhline(q, color="red", lw=0.8, ls="--")
    ax.set_ylabel("Зазор винта, м")
    if not plotted:
        ax.text(0.5, 0.5, "нет данных шасси / пиростарта", transform=ax.transAxes, ha="center")
    mark(ax)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def launch_history(r):
    n = r["launch"]["nominal"]
    h = n["history"]
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True)
    fig.suptitle("Пиростарт: переходный процесс", x=0.02, ha="left", fontsize=10, fontweight="bold")
    t = h["t"]
    vs = n["VS_takeoff_kt"] * 0.514444
    axs[0, 0].plot(t, h["V"], label="V, м/с")
    axs[0, 0].axhline(vs, color="red", lw=0.8, ls="--", label="VS")
    axs[0, 0].axhline(n["V_safe_kt"] * 0.514444, color="#e8743b", lw=0.8, ls=":", label="k·VS")
    axs[0, 0].legend(fontsize=7)
    axs[0, 1].plot(t, h["nx"], label="nx")
    axs[0, 1].plot(t, h["nz"], label="nz")
    axs[0, 1].legend(fontsize=7)
    axs[1, 0].plot(t, h["theta"], label="θ, °")
    axs[1, 0].plot(t, h["alpha"], label="α, °")
    axs[1, 0].plot(t, h["gamma"], label="θтр, °")
    axs[1, 0].axhline(n["alpha_stall_deg"], color="red", lw=0.8, ls="--")
    axs[1, 0].legend(fontsize=7)
    axs[1, 1].plot(t, np.array(h["Tb"]) / 1000, label="Ускорители, кН")
    axs[1, 1].plot(t, np.array(h["Te"]) / 1000, label="Маршевый, кН")
    axs[1, 1].plot(t, h["de"], label="δв, °")
    axs[1, 1].legend(fontsize=7)
    for a in axs[1]:
        a.set_xlabel("t, с")
    fig.tight_layout()
    return fig


def launch_trajectory(r):
    lc = r["launch"]
    fig, ax = _fig("Траектория старта (длина направляющей: исходная и варианты смещения тяги)")
    h = lc["nominal"]["history"]
    ax.plot(h["x"], h["z"], lw=2, label="расчётный вариант")
    tb = lc["nominal"]["burnout"]
    ax.plot([tb["x_m"]], [tb["h_m"]], "o", color=C[1], label="выгорание ускорителя")
    p = lc["params"]
    g = np.radians(p["rail_angle_deg"])
    L = p["rail_length_m"]
    x0, z0 = h["x"][0], h["z"][0]
    ax.plot([x0, x0 + L * np.cos(g)], [z0, z0 + L * np.sin(g)], color="k", lw=3, label="направляющая")
    ax.set_xlabel("x, м")
    ax.set_ylabel("H, м")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    return fig


def launch_sensitivity(r):
    sn = r["launch"]["sensitivity"]["rows"]
    e = [1000 * x["offset_m"] for x in sn]
    fig, ax = _fig("Смещение линии тяги ускорителя от ЦМ")
    ax.plot(e, [x["theta_dev_ap_deg"] for x in sn], "o-", label="Δθ с автопилотом")
    ax.plot(e, [x["theta_dev_free_deg"] for x in sn], "s--", label="Δθ без автопилота")
    ax.plot(e, [x["alpha_max_ap_deg"] for x in sn], "^-", label="α max с автопилотом")
    ax.axhline(r["launch"]["nominal"]["alpha_stall_deg"], color="red", lw=0.8, ls="--", label="α сваливания")
    ax.set_xlabel("Смещение, мм (+ — кабрирующий момент)")
    ax.set_ylabel("°")
    ax.legend(fontsize=7)
    return fig


def wind_gusts(r):
    w = r["wind"]
    vg, lg, sh = w["vertical_gust"], w["lateral_gust"], w["wind_shear"]
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.4))
    fig.suptitle("Порывы и сдвиг ветра (рули зажаты)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    s_ = vg["series_VC"]
    ax = axs[0, 0]
    ax.plot(s_["t"], s_["dn"], label="Δn")
    ax.plot(s_["t"], np.array(s_["wg"]) / max(max(s_["wg"]), 1e-6) * max(s_["dn"]), "--", color="0.6",
            label="порыв (норм.)")
    ax.axhline(next(x["dn_pratt"] for x in vg["rows"] if x["speed"] == "VC"), color="C3", lw=0.8, ls=":",
               label="Пратт")
    ax.set_xlabel("t, с"); ax.set_ylabel("Δn"); ax.set_title("Вертикальный порыв на VC", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(s_["t"], s_["theta_deg"], color="C2", lw=1, label="θ, °")
    ax2.set_ylabel("θ, °", color="C2")
    ax.legend(fontsize=7, loc="upper right")
    ax = axs[0, 1]
    H = [x["H_m"] for x in vg["tuning"]]
    ax.semilogx(H, [x["dn_peak"] for x in vg["tuning"]], "o-")
    ax.axvline(vg["H_reg_m"], color="C3", ls=":", label=f"норм. H = {vg['H_reg_m']:.1f} м")
    ax.set_xlabel("градиентное расстояние H, м"); ax.set_ylabel("Δn пик")
    ax.set_title("Влияние длины порыва (VC, 15.2 м/с)", fontsize=9); ax.legend(fontsize=7)
    ax = axs[1, 0]
    s_ = lg["series"]
    for k, lab in (("beta_deg", "β"), ("phi_deg", "φ"), ("psi_deg", "ψ")):
        ax.plot(s_["t"], s_[k], label=lab + ", °")
    ax.set_xlabel("t, с"); ax.set_title("Боковой порыв на VC", fontsize=9); ax.legend(fontsize=7)
    ax = axs[1, 1]
    s_ = sh["series"]
    ax.plot(s_["t"], s_["V_kt"], label="V, kt")
    ax.axhline(sh["VS0_kt"], color="C3", ls=":", label="VS0")
    ax.set_xlabel("t, с"); ax.set_ylabel("V, kt")
    ax2 = ax.twinx()
    ax2.plot(s_["t"], s_["dh_m"], color="C2", label="Δh, м")
    ax2.set_ylabel("Δh, м", color="C2")
    ax.set_title(f"Сдвиг ветра на заходе: −{sh['headwind_loss_ms']:.0f} м/с, ↓{sh['downdraft_ms']:.0f} м/с",
                 fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def wind_ground(r):
    w = r["wind"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    cw = w["crosswind"]
    ax = axs[0]
    x = [q["crosswind_ms"] for q in cw["rows"]]
    for k, lab in (("rudder_deg", "руль направления"), ("aileron_deg", "элероны"), ("bank_deg", "крен")):
        ax.plot(x, [q[k] for q in cw["rows"]], label=lab)
    ax.axvline(cw["limit_ms"], color="C3", ls=":", label=f"предел {cw['limit_ms']:.1f} м/с")
    ax.axvline(cw["required_ms"], color="0.5", ls="--", label="0.2·VS0")
    ax.set_xlabel("боковой ветер, м/с"); ax.set_ylabel("°"); ax.set_title("Скольжение на посадке", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1]
    f = w["field"]
    ax.plot([q["wind_ms"] for q in f], [q["takeoff_50ft_m"] for q in f], "o-", label="взлёт до 15 м")
    ax.plot([q["wind_ms"] for q in f], [q["landing_m"] for q in f], "s-", label="посадка с 15 м")
    ax.set_xlabel("ветер, м/с (+ встречный, − попутный)"); ax.set_ylabel("м")
    ax.set_title("Взлётная и посадочная дистанции", fontsize=9); ax.legend(fontsize=7)
    ax = axs[2]
    t = w["turbulence"]
    lv = list(dict.fromkeys(q["intensity"] for q in t))
    conds = list(dict.fromkeys(q["condition"] for q in t))
    xx = np.arange(len(lv))
    for i, c in enumerate(conds):
        ax.bar(xx + 0.38 * i, [next(q["n_rms"] for q in t if q["condition"] == c and q["intensity"] == l_) for l_ in lv],
               0.36, label=c)
    ax.set_xticks(xx + 0.19, lv); ax.set_ylabel("СКО Δn")
    ax.set_title("Турбулентность (Драйден)", fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


ALL = [("flow", airfoil_flow), ("flow", pressure_map), ("flow", spanwise_load), ("airfoil", airfoil_viscous), ("airfoil", airfoil_cp), ("aero", drag_polar), ("aero", drag_rise), ("stall", lift_curves),
       ("stall", spanwise_stall), ("performance", thrust_curves), ("performance", envelope),
       ("performance", climb), ("performance", payload_range), ("loads", vn),
       ("structures", wing_structure), ("structures", modes), ("propulsion", engine_deck), ("maneuver", ps_map), ("maneuver", doghouse),
       ("design", constraint), ("design", mission), ("design", weights), ("flutter", flutter_vg),
       ("fatigue", crack), ("dynamics", roots), ("dynamics", dyn_responses), ("dynamics", departure),
       ("wind", wind_gusts), ("wind", wind_ground),
       ("tail", tail_study), ("prop_sizing", prop_sizing), ("launch", launch_history), ("launch", launch_trajectory),
       ("launch", launch_sensitivity)]
