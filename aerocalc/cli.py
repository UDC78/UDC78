"""Командная строка AeroCalc.

  aerocalc analyze examples/bizjet.json -o out/      полный расчёт + HTML-отчёт + JSON + CSV
  aerocalc airfoil 2412 --alpha -4 0 4 8             2D CFD профиля (панельный метод)
  aerocalc airfoil-search naca 23 --t 10 14 --re 2e5 --sort ld   поиск профилей в базе
  aerocalc airfoil-info clarky -o prof/              геометрия, поляры Re 50k…1M, .dat
  aerocalc airfoil-compare clarky e387 naca2412 --re 2e5 -o cmp.html
  aerocalc airfoil-catalog -o catalog.html           интерактивный каталог (как airfoiltools)
  aerocalc airfoil-use uav.json s1223                поставить профиль на крыло
  aerocalc flow examples/fighter_stores.json -o flow/ 3D-обтекание: viewer.html (давление, линии тока)
  aerocalc model-info tank.stl --units mm            характеристики 3D-модели (STL/OBJ)
  aerocalc edit uav.json htail.arm=2.6 vtail.arm=2.55 tail_booms.spacing_m=1.8 -o uav2.json
                                                     изменить параметры (точечная нотация), с проверкой
  aerocalc prop-size examples/light_aircraft.json [--d-min 1.4 --d-max 2.3] [--rpm 2700] [--goal cruise]
                     [--apply [-o new.json]]           подбор (регулировка) диаметра винта
  aerocalc launch examples/uav_twin_boom.json -o launch/  пиростарт + хвостовое оперение
  aerocalc pyro examples/pyro_uav.json -o out/pyro   отдельный расчёт пиротехнического старта
  aerocalc pyro-init examples/uav_twin_boom.json -o my_pyro.json [--grain]  исходные данные старта по модели
  aerocalc pyro-motor examples/pyro_uav.json --temp -40 15 50   только двигатель (внутренняя баллистика)
  aerocalc ansys examples/bizjet.json -o ansys/      входные файлы ANSYS Fluent / Mechanical
  aerocalc project new "Имя" --client "..." --template examples/bizjet.json
  aerocalc project list | run <id> | status <id> "в работе"
  aerocalc serve --port 8000                         REST API
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analysis import ALL_MODULES


def _print_summary(res):
    print(f"\n=== {res['meta']['aircraft']} ===")
    for w in res.get("warnings", []):
        print(f"  ! {w}")
    for k, v in res["summary"].items():
        vv = f"{v:,.2f}".replace(",", " ") if isinstance(v, float) else v
        print(f"  {k:<45} {vv}")


def cmd_check(a):
    from .model import Aircraft
    ac = Aircraft.load(a.aircraft)
    msgs = ac.validate()
    print(f"{ac.name}: масса {ac.mass.mtow:.0f} кг, размах {ac.wing.span:.2f} м, профиль {ac.wing.airfoil}")
    if not msgs:
        print("Исходные данные корректны.")
    for m in msgs:
        print(" -", m)
    return 0


def cmd_analyze(a):
    from .analysis import run_analysis
    from .model import Aircraft
    from .report import write_csv_tables, write_report
    ac = Aircraft.load(a.aircraft)
    res = run_analysis(ac, a.modules.split(",") if a.modules else None, quick=a.quick)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if "pyro" in res:
        from .pyro.report import write_pyro_report
        write_pyro_report(res["pyro"], out / "pyro_report.html")
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res, out / "report.html")
    write_csv_tables(res, out / "csv")
    _print_summary(res)
    print(f"\nОтчёт: {out / 'report.html'}\nДанные: {out / 'results.json'}, {out / 'csv'} (datasheet.csv — "
          "сводная ведомость)")
    if "pyro" in res:
        print(f"Пиростарт (полный расчёт): {out / 'pyro_report.html'}")
    if not a.no_viewer:
        from .viewer import write_viewer
        write_viewer(ac, out / "viewer.html")
        print(f"3D-обтекание: {out / 'viewer.html'}")
    return 0


def cmd_wind(a):
    from .analysis import run_analysis
    from .model import Aircraft
    from .report import write_report
    ac = Aircraft.load(a.aircraft)
    res = run_analysis(ac, ["aero", "performance", "loads", "stability", "ground", "wind"])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    write_report(res, out / "report.html")
    w = res["wind"]
    print(f"=== {ac.name}: ветер, порывы, турбулентность ===")
    for r in w["vertical_gust"]["rows"]:
        print(f"  Порыв {r['Ude_ms']:.1f} м/с на {r['speed']} ({r['V_kt']:.0f} kt): Δn = {r['dn_peak']:.2f} "
              f"(Пратт {r['dn_pratt']:.2f}), α до {r['alpha_peak_deg']:.1f}°, подброс {r['dh_max_m']:.1f} м")
    lg, sh, cw, pk = w["lateral_gust"], w["wind_shear"], w["crosswind"], w["parked"]
    print(f"  Боковой порыв: β до {lg['beta_peak_deg']:.1f}°, крен до {lg['phi_peak_deg']:.1f}°")
    print(f"  Сдвиг ветра на заходе: Vmin = {sh['V_min_over_VS0']:.2f}·VS0, потеря высоты {sh['h_loss_m']:.0f} м")
    for t in w["turbulence"]:
        print(f"  Турбулентность {t['intensity']:9s} ({t['condition']}): СКО Δn {t['n_rms']:.3f}, "
              f"крен до {t['phi_peak_deg']:.1f}° — {t['ride']}")
    print(f"  Боковой ветер: предел {cw['limit_ms']:.1f} м/с ({cw['limit_reason']}), нужно ≥ {cw['required_ms']:.1f}")
    print(f"  Стоянка: отрыв при {pk['wind_lift_empty_ms']:.0f} м/с, опрокидывание при {pk['wind_overturn_ms']:.0f} м/с, "
          f"швартовка при ветре > {pk['tie_down_above_ms']:.0f} м/с")
    for x in w["warnings"]:
        print("  !", x)
    if not a.no_viewer:
        from .viewer import write_viewer
        write_viewer(ac, out / "viewer.html", n_lines=40)
        print(f"\n3D-анимация (режим «Ветер»): {out / 'viewer.html'}")
    print(f"Отчёт: {out / 'report.html'}")
    return 0


def cmd_flow(a):
    from .mesh import save_obj, save_stl
    from .model import Aircraft
    from .viewer import write_viewer
    ac = Aircraft.load(a.aircraft)
    ac.validate()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    r = write_viewer(ac, out / "viewer.html", alphas=a.alpha, mach=a.mach, n_lines=a.lines)
    fm = r["flow"]["model"]
    save_stl(fm.meshes, out / "aircraft.stl")
    save_obj(fm.meshes, out / "aircraft.obj")
    summary = []
    for c in r["flow"]["cases"]:
        el = []
        for srf in c["surfaces"]:
            if srf["cp"] is not None:
                el.append({"name": srf["name"], "kind": srf["kind"], "cp_min": float(min(srf["cp"])),
                           "cp_max": float(max(srf["cp"]))})
        summary.append({"alpha_deg": c["alpha_deg"], "mach": c["mach"], "CL": c["CL_lattice"],
                        "CL_wing": c["CL_wing"], "CL_htail": c["CL_htail"], "strips": c["strips"], "elements": el})
    (out / "flow.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for w in r["warnings"]:
        print(f"  ! {w}")
    for c in summary:
        print(f"α = {c['alpha_deg']:5.1f}°  M = {c['mach']:.2f}  CL = {c['CL']:.3f} (крыло {c['CL_wing']:.3f}, "
              f"ГО {c['CL_htail']:.3f})")
        for e in c["elements"]:
            print(f"    {e['name']:<28} Cp {e['cp_min']:7.2f} … {e['cp_max']:5.2f}")
    print(f"\n3D-просмотр: {out / 'viewer.html'}\nГеометрия: {out / 'aircraft.stl'}, {out / 'aircraft.obj'}"
          f"\nДанные: {out / 'flow.json'}")
    return 0


def cmd_model_info(a):
    from .mesh import load_mesh
    m = load_mesh(a.file, units=a.units)
    p = m.properties(0)
    print(f"{a.file}: {p['n_faces']} граней, {p['n_vertices']} вершин, замкнутая: {'да' if p['closed'] else 'нет'}")
    print(f"  габариты, м: x {p['bbox_min'][0]:.3f}…{p['bbox_max'][0]:.3f}, y {p['bbox_min'][1]:.3f}…"
          f"{p['bbox_max'][1]:.3f}, z {p['bbox_min'][2]:.3f}…{p['bbox_max'][2]:.3f}")
    print(f"  длина {p['length_m']:.3f} м, площадь поверхности {p['wetted_area_m2']:.3f} м², объём "
          f"{p['volume_m3']:.4f} м³ ({1000 * p['volume_m3']:.0f} л)")
    print(f"  макс. площадь сечения {p['max_section_area_m2']:.4f} м², экв. диаметр {p['equivalent_diameter_m']:.3f} м, "
          f"удлинение {p['fineness']:.1f}")
    if not p["closed"]:
        print("  ! сетка не замкнута: объём и площадь сечения приблизительны, панельный метод менее точен")
    return 0


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        low = text.strip().lower()
        if low in ("true", "да", "yes"):
            return True
        if low in ("false", "нет", "no"):
            return False
        return text


def edit_dict(data: dict, assignments: list[str]) -> list[tuple[str, object, object]]:
    """Применяет присваивания вида a.b.c=значение (индексы списков — числа). Возвращает (ключ, было, стало)."""
    changes = []
    for asg in assignments:
        if "=" not in asg:
            raise ValueError(f"ожидается ключ=значение: {asg!r}")
        key, val = asg.split("=", 1)
        parts = key.strip().split(".")
        node = data
        for p_ in parts[:-1]:
            if isinstance(node, list):
                node = node[int(p_)]
            else:
                node = node.setdefault(p_, {})
        last = parts[-1]
        new = _parse_value(val)
        if isinstance(node, list):
            old = node[int(last)]
            node[int(last)] = new
        else:
            old = node.get(last)
            if isinstance(old, (int, float)) and not isinstance(old, bool) and isinstance(new, str):
                raise ValueError(f"{key}: ожидается число, получено {val!r}")
            node[last] = new
        changes.append((key, old, new))
    return changes


def cmd_edit(a):
    from .model import Aircraft
    src = Path(a.aircraft)
    data = json.loads(src.read_text(encoding="utf-8"))
    changes = edit_dict(data, a.set)
    ac = Aircraft.from_dict(data)          # неизвестные поля и типы — ValueError
    warns = ac.validate()                  # грубые ошибки — ValueError
    out = Path(a.output) if a.output else src
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, old, new in changes:
        print(f"  {k}: {old} → {new}")
    for w in warns:
        print(f"  ! {w}")
    if ac.fuselage.tail_type == "twin_boom" or any(k.startswith(("htail", "vtail", "tail_booms")) for k, _, _ in changes):
        from .aerodynamics import Aerodynamics
        from .stability import static_stability
        aero = Aerodynamics(ac)
        st = static_stability(ac, aero)
        print(f"  V_ГО = {st['VH']:.3f}, V_ВО = {st['VV']:.4f}, фокус {100 * st['neutral_point_mac']:.1f} % САХ, "
              f"запас (зад. центр.) {100 * st['static_margin_aft']:.1f} % САХ")
        if ac.fuselage.tail_type == "twin_boom":
            from .tail_arm import layout
            ly = layout(ac, aero.pf)
            print(f"  длина хвостовых балок {ly['boom_length']:.2f} м, размах ГО {ly['htail_pf'].b:.2f} м")
    print(f"Сохранено: {out}")
    return 0


def cmd_prop_size(a):
    from .model import Aircraft
    from .propsize import GOALS, apply_diameter, prop_sweep
    src = Path(a.aircraft)
    data = json.loads(src.read_text(encoding="utf-8"))
    ac = Aircraft.from_dict(data)
    r = prop_sweep(ac, d_min=a.d_min, d_max=a.d_max, n=a.n, rpm=a.rpm, goal=a.goal, pyro=not a.no_pyro)
    print(f"\n=== Подбор диаметра винта: {ac.name} ({r['rpm']:.0f} об/мин) ===")
    print(f"{'D, м':>7} {'Тяга, Н':>8} {'Vy, м/с':>8} {'Взлёт, м':>9} {'КПД кр.':>8} {'кг/ч':>7} "
          f"{'Mконца':>11} {'Зазор, м':>9}  Ограничения")
    for x in r["rows"]:
        fuel = "—" if x["fuel_cruise_kg_h"] is None else f"{x['fuel_cruise_kg_h']:.2f}"
        gc = "—" if x.get("ground_clearance_m") is None else f"{x['ground_clearance_m']:.2f}"
        mark = "*" if abs(x["diameter_m"] - (r["recommended_m"] or -1)) < 1e-9 else " "
        print(f"{mark}{x['diameter_m']:6.3f} {x['static_thrust_N']:8.0f} {x['roc_ms']:8.2f} {x['takeoff_m']:9.0f} "
              f"{x['eta_cruise']:8.3f} {fuel:>7} {x['tip_mach_static']:5.2f}/{x['tip_mach_cruise']:.2f} {gc:>9}  "
              + ("ok" if x["ok"] else "; ".join(x["limits"])))
    print()
    for g, o in r["optima"].items():
        print(f"  {o['label']}: D = {o['diameter_m']:.3f} м")
    rng = r["feasible_range_m"]
    print(f"  Допустимый диапазон: {rng[0]:.3f}…{rng[1]:.3f} м" if rng else "  Допустимых диаметров нет")
    for n in r["notes"]:
        print(f"  ! {n}")
    if a.apply:
        if not r["recommended_m"]:
            raise ValueError("нечего применять: нет допустимого диаметра")
        out = Path(a.output) if a.output else src
        out.write_text(json.dumps(apply_diameter(data, r["recommended_m"], a.rpm), ensure_ascii=False, indent=2)
                       + "\n", encoding="utf-8")
        print(f"Диаметр {r['recommended_m']:.3f} м ({GOALS[a.goal][0]}) записан: {out}")
    return 0


def cmd_launch(a):
    from .analysis import run_analysis
    from .model import Aircraft
    from .report import write_report
    ac = Aircraft.load(a.aircraft)
    if a.type:
        ac.launch.type = a.type
    if ac.launch.type == "none":
        raise ValueError("в исходных данных launch.type = none: задайте rail или ground (или --type)")
    res = run_analysis(ac, ["aero", "stability", "tail", "launch"])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "launch.json").write_text(json.dumps(res["launch"], ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res, out / "report.html")
    _print_summary(res)
    lc = res["launch"]
    if "nominal" in lc:
        for v in lc["nominal"]["verdict"]:
            print(f"  → {v}")
    print(f"\nОтчёт: {out / 'report.html'}\nДанные: {out / 'launch.json'}")
    return 0


def cmd_pyro(a):
    from .pyro import PyroConfig, run_pyro
    from .pyro.config import config_from_aircraft
    from .pyro.report import write_pyro_csv, write_pyro_report
    raw = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if "wing" in raw:                       # полная модель самолёта → исходные данные старта по блоку launch
        from .model import Aircraft
        ac = Aircraft.load(a.config)
        if ac.launch.type != "rail":
            raise ValueError("в модели самолёта нет старта с направляющей (launch.type = rail)")
        cfg = config_from_aircraft(ac)
    else:
        cfg = PyroConfig.load(a.config)
    if a.runs is not None:
        cfg.dispersion.runs = a.runs
    res = run_pyro(cfg, quick=a.quick)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pyro_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_pyro_report(res, out / "pyro_report.html")
    write_pyro_csv(res, out / "csv")
    print(f"\n=== {res['meta']['name']} ===")
    for w in res["warnings"]:
        print(f"  ! {w}")
    for k, v in res["summary"].items():
        vv = f"{v:,.2f}".replace(",", " ") if isinstance(v, float) else v
        print(f"  {k:<45} {vv}")
    for c in res["conclusion"]:
        print(f"  [{'?' if c['ok'] is None else ('+' if c['ok'] else '–')}] {c['item']}")
    print(f"\nОтчёт: {out / 'pyro_report.html'}\nДанные: {out / 'pyro_results.json'}, {out / 'csv'}")
    return 1 if res["status"] == "fail" else 0


def cmd_pyro_init(a):
    from .pyro.config import Motor, config_from_aircraft
    cfg = config_from_aircraft(a.aircraft)
    if a.grain:
        m = Motor(mode="grain", count=cfg.motor.count, case_mass_kg=cfg.motor.case_mass_kg,
                  angle_deg=cfg.motor.angle_deg, offset_m=cfg.motor.offset_m)
        cfg.motor = m
    d = cfg.to_dict()
    Path(a.output).write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Исходные данные пиростарта: {a.output} (характеристики самолёта рассчитаны по {a.aircraft})")
    return 0


def cmd_pyro_motor(a):
    from .pyro import PyroConfig, motor_curve
    cfg = PyroConfig.load(a.config)
    cfg.validate()
    m = cfg.motor
    print(f"Ускоритель: режим {m.mode}, {m.count} шт.")
    print(f"{'T, °C':>7} {'F ср., Н':>10} {'F макс., Н':>11} {'t, с':>6} {'I, Н·с':>9} {'Isp, с':>7} {'p макс., МПа':>13}")
    for T in a.temp or cfg.temperatures_C:
        c = motor_curve(m, T, cfg.environment.altitude_m)
        pmax = f"{c['pc_max_MPa']:13.2f}" if "pc_max_MPa" in c else f"{'—':>13}"
        print(f"{T:7.0f} {c['F_mean_N']:10.0f} {c['F_max_N']:11.0f} {c['burn_time_s']:6.2f} {c['impulse_Ns']:9.0f} "
              f"{c['isp_s']:7.1f} {pmax}")
        for n_ in c["notes"]:
            print(f"        ! {n_}")
    return 0


def cmd_airfoil(a):
    from .airfoils import get_airfoil
    from .panel2d import solve_airfoil
    print(f"{get_airfoil(a.code).name}, Re = {a.re:.2e}, M = {a.mach} (панельный метод, невязкий)")
    print(f"{'α, °':>6} {'cl':>8} {'cm¼':>8} {'cd':>8} {'Cp min':>8} {'M крит':>7}")
    for al in a.alpha:
        r = solve_airfoil(a.code, al, a.panels, a.re, a.mach)
        print(f"{al:6.1f} {r.cl:8.4f} {r.cm_c4:8.4f} {r.cd_profile:8.5f} {r.cp_min:8.3f} {r.mach_crit:7.3f}")
    return 0


def cmd_airfoil_search(a):
    from .airfoil_catalog import SORT_KEYS, ranked
    rows = ranked(" ".join(a.query), a.t[0] / 100, a.t[1] / 100, a.camber[0] / 100, a.camber[1] / 100, a.re,
                  a.sort, a.limit)
    if not rows:
        print("Ничего не найдено")
        return 1
    print(f"Профили (сортировка: {SORT_KEYS[a.sort][2]}; характеристики при Re = {rows[0]['re']:.0f}, Ncrit = 9)")
    print(f"{'Имя':<16} {'t, %':>6} {'f, %':>6} {'(Cl/Cd)max':>10} {'Clmax':>6} {'Cd min':>8}  Описание")
    for r in rows:
        print(f"{r['name']:<16} {100 * r['thickness']:6.2f} {100 * r['camber']:6.2f} {r['ld_max']:10.1f} "
              f"{r['cl_max']:6.2f} {r['cd_min']:8.5f}  {r['title'][:50]}")
    return 0


def cmd_airfoil_info(a):
    from .airfoil_catalog import info, info_html, write
    res = a.re or None
    d = info(a.name, res or (5e4, 1e5, 2e5, 5e5, 1e6), a.ncrit)
    af, pr = d["airfoil"], d["properties"]
    print(f"\n=== {af.name} — {af.title} ===")
    print(f"  толщина {100 * pr['thickness']:.2f} % при {100 * pr['x_thickness']:.1f} %, кривизна "
          f"{100 * pr['camber']:.2f} % при {100 * pr['x_camber']:.1f} %, радиус носка {100 * pr['le_radius']:.2f} %")
    print(f"  {'Re':>9} {'Clmax':>6} {'αкрит':>6} {'(Cl/Cd)max':>10} {'α':>5} {'Cd min':>8} {'α0':>6} {'Cm0':>7}")
    for p in d["polars"]:
        print(f"  {p['re']:9.0f} {p['cl_max']:6.3f} {p['alpha_stall_deg']:6.1f} {p['ld_max']:10.1f} "
              f"{p['alpha_ld_max_deg']:5.1f} {p['cd_min']:8.5f} {p['alpha0_deg']:6.2f} {p['cm0']:7.3f}")
    if a.output:
        out = Path(a.output)
        print("Страница профиля:", write(out / f"{af.name}.html", info_html(a.name, res or (5e4, 1e5, 2e5, 5e5, 1e6), a.ncrit)))
        print("Координаты:", write(out / f"{af.name}.dat", af.dat_text(100)))
    return 0


def cmd_airfoil_compare(a):
    from .airfoil_catalog import compare_html, write
    print("Сравнение:", write(a.output, compare_html(a.names, a.re, a.ncrit)))
    return 0


def cmd_airfoil_catalog(a):
    from .airfoil_catalog import catalog_html, write
    print("Каталог профилей:", write(a.output, catalog_html()))
    return 0


def airfoil_use_data(data: dict, name: str, spec: str | None = None, base_dir=None) -> tuple[dict, dict]:
    """Поставить профиль на крыло в исходных данных (dict): профиль, толщина, Clmax по вязкой поляре при Re 1.2·VS."""
    from .aerodynamics import Aerodynamics
    from .airfoils import get_airfoil
    from .atmosphere import isa
    from .model import Aircraft
    from .neuralfoil import viscous_polar
    from .units import G0
    af = get_airfoil(name)
    spec = spec or name
    w = data.setdefault("wing", {})
    old = (w.get("airfoil"), w.get("thickness_ratio"), w.get("airfoil_clmax"))
    w["airfoil"] = spec if spec.lower().endswith(".dat") else af.name.replace("NACA ", "")
    w["thickness_ratio"] = round(af.properties()["thickness"], 4)
    ac = Aircraft.from_dict(data, base_dir)
    aero = Aerodynamics(ac)
    at = isa(0.0)
    vs = (2 * ac.mass.mtow * G0 / (at.rho * ac.wing.area * aero.clmax("clean"))) ** 0.5
    re = at.rho * 1.2 * vs * aero.pf.mac / at.mu
    w["airfoil_clmax"] = round(viscous_polar(name, re)["cl_max"], 3)
    return data, {"old": old, "re": re, "title": af.title}


def cmd_airfoil_use(a):
    src = Path(a.aircraft)
    data = json.loads(src.read_text(encoding="utf-8"))
    spec = a.name
    if a.name.lower().endswith(".dat"):                     # свой файл — копия рядом с исходными данными
        dst = (Path(a.output) if a.output else src).resolve().parent / Path(a.name).name
        if Path(a.name).resolve() != dst:
            dst.write_text(Path(a.name).read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        spec = dst.name
    data, info = airfoil_use_data(data, a.name, spec)
    w, old, re = data["wing"], info["old"], info["re"]
    out = Path(a.output) if a.output else src
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  wing.airfoil: {old[0]} → {w['airfoil']}")
    print(f"  wing.thickness_ratio: {old[1]} → {w['thickness_ratio']}")
    print(f"  wing.airfoil_clmax: {old[2]} → {w['airfoil_clmax']} (вязкая поляра при Re = {re:.3g})")
    print(f"Сохранено: {out}. Пересчитайте: aerocalc analyze {out}")
    return 0


def cmd_ansys(a):
    from .aerodynamics import Aerodynamics
    from .ansys_export import export_ansys
    from .loads import vn_diagram
    from .model import Aircraft
    from .performance import Performance
    from .structures import wing_fem
    ac = Aircraft.load(a.aircraft)
    aero = Aerodynamics(ac)
    vn = vn_diagram(ac, aero, Performance(ac, aero))
    fem = wing_fem(ac, aero, vn)
    for f in export_ansys(ac, aero, fem, a.output):
        print("  ", f)
    return 0


def cmd_project(a):
    from . import projects as P
    if a.action == "new":
        m = P.create_project(a.name, a.client or "", a.template)
        print(f"Создан проект {m['id']}. Исходные данные: {P.workspace() / m['id'] / 'aircraft.json'}")
    elif a.action == "list":
        rows = P.list_projects()
        if not rows:
            print("Проектов нет")
        for r in rows:
            print(f"  {r['id']:<30} {r['status']:<16} расчётов: {r['runs']:<3} {r['client']}  ({r['updated']})")
    elif a.action == "run":
        r = P.run_project(a.name)
        print(f"Расчёт {r['run']} сохранён в {r['dir']}")
    elif a.action == "status":
        P.set_status(a.name, a.value)
        print("Статус обновлён")
    return 0


def cmd_serve(a):
    from .api import serve
    serve(a.host, a.port)
    return 0


def _safe_streams():
    """Консоль Windows (cp866/cp1251) и exe без консоли: печать без ошибок кодировки."""
    import os
    for name in ("stdout", "stderr"):
        st = getattr(sys, name)
        if st is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
        elif hasattr(st, "reconfigure"):
            try:
                st.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv=None):
    _safe_streams()
    p = argparse.ArgumentParser(prog="aerocalc", description="AeroCalc — расчёт характеристик самолёта")
    p.add_argument("--version", action="version", version=f"AeroCalc {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze", help="полный расчёт самолёта")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="out")
    s.add_argument("--modules", help="через запятую: " + ",".join(ALL_MODULES))
    s.add_argument("--no-viewer", action="store_true", help="не строить 3D-просмотр обтекания")
    s.add_argument("--quick", action="store_true", help="быстрый полный расчёт пиростарта (≤ 40 испытаний)")
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("check", help="проверить исходные данные самолёта")
    s.add_argument("aircraft")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("flow", help="3D-просмотр: давление, линии тока, сечения течения, МКЭ крыла, анимация ветра")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="flow")
    s.add_argument("--alpha", type=float, nargs="+", help="углы атаки, ° (по умолчанию крейсерский и +6°)")
    s.add_argument("--mach", type=float, help="число Маха (по умолчанию крейсерское)")
    s.add_argument("--lines", type=int, default=70, help="число линий тока")
    s.set_defaults(func=cmd_flow)

    s = sub.add_parser("wind", help="ветер, порывы, сдвиг ветра, турбулентность, боковой ветер (+ 3D-анимация)")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="wind")
    s.add_argument("--no-viewer", action="store_true")
    s.set_defaults(func=cmd_wind)

    s = sub.add_parser("model-info", help="геометрические характеристики 3D-модели STL/OBJ")
    s.add_argument("file")
    s.add_argument("--units", default="m", choices=["m", "mm", "cm", "in", "ft"])
    s.set_defaults(func=cmd_model_info)

    s = sub.add_parser("edit", help="изменить параметры самолёта: ключ=значение (напр. htail.arm=2.6)")
    s.add_argument("aircraft")
    s.add_argument("set", nargs="+", metavar="ключ=значение")
    s.add_argument("-o", "--output", help="куда сохранить (по умолчанию — исходный файл)")
    s.set_defaults(func=cmd_edit)

    s = sub.add_parser("prop-size", help="подбор (регулировка) диаметра воздушного винта")
    s.add_argument("aircraft")
    s.add_argument("--d-min", type=float, help="минимальный диаметр, м (по умолчанию 0.6·D)")
    s.add_argument("--d-max", type=float, help="максимальный диаметр, м (по умолчанию 1.4·D)")
    s.add_argument("-n", type=int, default=15, help="число диаметров")
    s.add_argument("--rpm", type=float, help="обороты винта (другой редуктор), об/мин")
    s.add_argument("--goal", default="climb", choices=["climb", "takeoff", "cruise", "static"],
                   help="цель: climb — Vy, takeoff — взлётная дистанция, cruise — расход, static — тяга на месте")
    s.add_argument("--no-pyro", action="store_true", help="без проверки зазоров пиростарта")
    s.add_argument("--apply", action="store_true", help="записать рекомендуемый диаметр в исходные данные")
    s.add_argument("-o", "--output", help="куда сохранить при --apply (по умолчанию — исходный файл)")
    s.set_defaults(func=cmd_prop_size)

    s = sub.add_parser("launch", help="расчёт пиротехнического старта (направляющая / RATO)")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="launch")
    s.add_argument("--type", choices=["rail", "ground"], help="переопределить launch.type")
    s.set_defaults(func=cmd_launch)

    s = sub.add_parser("pyro", help="расчёт пиротехнического старта (исходные данные старта или модель самолёта)")
    s.add_argument("config")
    s.add_argument("-o", "--output", default="pyro")
    s.add_argument("--runs", type=int, help="число статистических испытаний")
    s.add_argument("--quick", action="store_true", help="быстрый расчёт (грубая сетка, ≤ 40 испытаний)")
    s.set_defaults(func=cmd_pyro)

    s = sub.add_parser("pyro-init", help="исходные данные пиростарта по полной модели самолёта")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="pyro_config.json")
    s.add_argument("--grain", action="store_true", help="двигатель с расчётом внутренней баллистики")
    s.set_defaults(func=cmd_pyro_init)

    s = sub.add_parser("pyro-motor", help="характеристики порохового ускорителя по температуре заряда")
    s.add_argument("config")
    s.add_argument("--temp", type=float, nargs="+")
    s.set_defaults(func=cmd_pyro_motor)

    s = sub.add_parser("airfoil-search", help="поиск профилей в базе (как airfoiltools): имя, толщина, кривизна")
    s.add_argument("query", nargs="*", help="имя или слова описания: naca 23, clark, s1223")
    s.add_argument("--t", type=float, nargs=2, default=[0, 100], metavar=("МИН", "МАКС"), help="толщина, %% хорды")
    s.add_argument("--camber", type=float, nargs=2, default=[-10, 20], metavar=("МИН", "МАКС"), help="кривизна, %%")
    s.add_argument("--re", type=float, default=2e5, help="Re для характеристик (50 000…1 000 000)")
    s.add_argument("--sort", default="ld", choices=["ld", "clmax", "cdmin", "name", "thickness"])
    s.add_argument("--limit", type=int, default=30)
    s.set_defaults(func=cmd_airfoil_search)

    s = sub.add_parser("airfoil-info", help="профиль: геометрия и вязкие поляры при нескольких Re (+ HTML, .dat)")
    s.add_argument("name", help="NACA 4/5, имя из базы или файл .dat")
    s.add_argument("--re", type=float, nargs="+", help="числа Рейнольдса (по умолчанию 5e4 1e5 2e5 5e5 1e6)")
    s.add_argument("--ncrit", type=float, default=9.0)
    s.add_argument("-o", "--output", help="папка для страницы профиля и .dat")
    s.set_defaults(func=cmd_airfoil_info)

    s = sub.add_parser("airfoil-compare", help="сравнение профилей при одном Re (HTML)")
    s.add_argument("names", nargs="+")
    s.add_argument("--re", type=float, default=2e5)
    s.add_argument("--ncrit", type=float, default=9.0)
    s.add_argument("-o", "--output", default="airfoil_compare.html")
    s.set_defaults(func=cmd_airfoil_compare)

    s = sub.add_parser("airfoil-catalog", help="интерактивный каталог профилей (HTML, работает без интернета)")
    s.add_argument("-o", "--output", default="airfoil_catalog.html")
    s.set_defaults(func=cmd_airfoil_catalog)

    s = sub.add_parser("airfoil-use", help="поставить профиль на крыло: профиль, толщина и Clmax профиля")
    s.add_argument("aircraft")
    s.add_argument("name", help="NACA 4/5, имя из базы или файл .dat")
    s.add_argument("-o", "--output", help="куда сохранить (по умолчанию — исходный файл)")
    s.set_defaults(func=cmd_airfoil_use)

    s = sub.add_parser("airfoil", help="2D панельный расчёт профиля (NACA, база, .dat), невязкий")
    s.add_argument("code")
    s.add_argument("--alpha", type=float, nargs="+", default=[-4, 0, 4, 8, 12])
    s.add_argument("--re", type=float, default=3e6)
    s.add_argument("--mach", type=float, default=0.0)
    s.add_argument("--panels", type=int, default=160)
    s.set_defaults(func=cmd_airfoil)

    s = sub.add_parser("ansys", help="экспорт входных файлов ANSYS Fluent/Mechanical")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="ansys_export")
    s.set_defaults(func=cmd_ansys)

    s = sub.add_parser("project", help="управление проектами")
    s.add_argument("action", choices=["new", "list", "run", "status"])
    s.add_argument("name", nargs="?", help="имя (new) или id проекта")
    s.add_argument("value", nargs="?", help="новый статус")
    s.add_argument("--client")
    s.add_argument("--template")
    s.set_defaults(func=cmd_project)

    s = sub.add_parser("serve", help="запустить REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    a = p.parse_args(argv)
    if a.cmd == "project" and a.action != "list" and not a.name:
        p.error("укажите имя или id проекта")
    try:
        return a.func(a)
    except (ValueError, FileNotFoundError, KeyError, IndexError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
