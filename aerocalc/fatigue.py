"""Ресурс конструкции крыла: усталость (safe-life) и живучесть (damage tolerance).

* Спектр нагружения: повторяемость перегрузок на 1000 лётных часов (иллюстративные
  обобщённые спектры манёвренного / транспортного / лёгкого самолёта — для реальной
  программы заменяются спектром заказчика) + цикл «земля–воздух–земля» (ЗВЗ).
* Напряжение в корне крыла на 1g — из МКЭ; местное напряжение = Kt·σ.
* Кривая усталости Басквина с поправкой Гудмана на среднее напряжение, гипотеза Майнера.
* Рост трещины по закону Пэриса от исходного дефекта до критической длины (K_IC при
  напряжении эксплуатационной нагрузки), интервал осмотров = t_крит / 2.
"""
from __future__ import annotations

import math

import numpy as np

# накопленная повторяемость на 1000 ч: перегрузка (абсолютная для манёвренных, приращение для прочих)
SPECTRA = {
    "fighter": {"kind": "absolute", "flight_h": 1.3,
                "levels": [2, 3, 4, 5, 6, 7, 8, 9], "exceed": [30000, 12000, 5000, 2000, 800, 250, 60, 8]},
    "transport": {"kind": "delta", "flight_h": 2.0,
                  "levels": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], "exceed": [2e5, 3e4, 4000, 600, 100, 15, 1]},
    "general": {"kind": "delta", "flight_h": 1.2,
                "levels": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "exceed": [2e4, 2000, 200, 30, 4, 0.5]},
}


def _spectrum_name(ac):
    f = ac.fatigue.spectrum
    if f != "auto":
        return f
    return {"MIL": "fighter", "CS-25": "transport"}.get(ac.operations.certification, "general")


def load_cycles(ac, n_limit):
    """Список циклов (n_min, n_max, число на 1000 ч)."""
    sp = SPECTRA[_spectrum_name(ac)]
    lv, ex = sp["levels"], sp["exceed"]
    cyc = []
    for i in range(len(lv)):
        nxt = ex[i + 1] if i + 1 < len(ex) else 0.0
        count = ex[i] - nxt
        hi = lv[i + 1] if i + 1 < len(lv) else lv[i]
        level = 0.5 * (lv[i] + hi)
        if sp["kind"] == "absolute":
            cyc.append((1.0, min(level, n_limit), count))
        else:
            cyc.append((1 - level, 1 + level, count))
    flights = 1000 / sp["flight_h"]
    cyc.append((-0.3, 1.0, flights))                      # ЗВЗ: стоянка (крыло нагружено вниз) → полёт
    return cyc, sp


def fatigue_analysis(ac, fem: dict, vn: dict) -> dict:
    fa = ac.fatigue
    mat = ac.structure.material
    crit = next(c for c in fem["cases"] if c["name"] == fem["critical_case"])
    n_d = crit["n"]
    sigma_lim = max(crit["sigma_bending_MPa"]) * 1e6            # корень, эксплуатационная нагрузка
    s1g = sigma_lim / n_d
    cycles, sp = load_cycles(ac, vn["n_limit_pos"])
    rows, D = [], 0.0
    for nmin, nmax, cnt in cycles:
        smax, smin = fa.kt * s1g * nmax, fa.kt * s1g * nmin
        sa, sm = (smax - smin) / 2, (smax + smin) / 2
        sar = sa / max(1 - sm / mat.sigma_ult, 0.05)              # Гудман
        N = 0.5 * (sar / fa.sn_sigma_f) ** (1 / fa.sn_b)
        d = cnt / N
        D += d
        rows.append({"n_min": nmin, "n_max": nmax, "cycles_per_1000h": cnt,
                     "sigma_max_MPa": smax / 1e6, "sigma_min_MPa": smin / 1e6,
                     "N_allow": N, "damage": d})
    life = 1000 / D if D > 0 else float("inf")
    safe = life / fa.scatter_factor

    # ---------------- живучесть (Пэрис), номинальное напряжение без Kt
    a0 = fa.initial_flaw_mm / 1000
    ac_crit = (fa.K_IC / (fa.beta_geometry * sigma_lim / 1e6)) ** 2 / math.pi
    S = 0.0
    for nmin, nmax, cnt in cycles:
        ds = max(s1g * nmax, 0) - max(s1g * nmin, 0)
        S += cnt / 1000 * (ds / 1e6) ** fa.paris_m                 # на лётный час
    curve = []
    t, a = 0.0, a0
    if S > 0 and ac_crit > a0:
        k = fa.paris_C * (fa.beta_geometry * math.sqrt(math.pi)) ** fa.paris_m * S
        for a_i in np.geomspace(a0, ac_crit, 120):
            if a_i > a:
                # ∫ a^(−m/2) da / k
                m2 = fa.paris_m / 2
                t += (a_i ** (1 - m2) - a ** (1 - m2)) / ((1 - m2) * k)
                a = a_i
            curve.append({"hours": t, "a_mm": a * 1000})
        t_crit = t
    else:
        t_crit = float("inf")
    insp = t_crit / 2
    return {
        "spectrum": _spectrum_name(ac), "spectrum_note": "обобщённый иллюстративный спектр",
        "sigma_1g_MPa": s1g / 1e6, "sigma_limit_MPa": sigma_lim / 1e6, "kt": fa.kt,
        "cycles": rows, "damage_per_1000h": D, "fatigue_life_h": life,
        "safe_life_h": safe, "design_life_h": fa.design_life_hours,
        "safe_life_ok": safe >= fa.design_life_hours,
        "crack": {"a0_mm": a0 * 1000, "a_crit_mm": ac_crit * 1000, "growth_life_h": t_crit,
                  "inspection_interval_h": insp, "curve": curve,
                  "ok": t_crit >= 2 * fa.design_life_hours if ac.operations.certification == "MIL"
                  else insp > 0},
    }
