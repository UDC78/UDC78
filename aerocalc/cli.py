"""Командная строка AeroCalc.

  aerocalc analyze examples/bizjet.json -o out/      полный расчёт + HTML-отчёт + JSON + CSV
  aerocalc airfoil 2412 --alpha -4 0 4 8             2D CFD профиля
  aerocalc flow examples/fighter_stores.json -o flow/ 3D-обтекание: viewer.html (давление, линии тока)
  aerocalc model-info tank.stl --units mm            характеристики 3D-модели (STL/OBJ)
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


def cmd_analyze(a):
    from .analysis import run_analysis
    from .model import Aircraft
    from .report import write_csv_tables, write_report
    ac = Aircraft.load(a.aircraft)
    res = run_analysis(ac, a.modules.split(",") if a.modules else None)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res, out / "report.html")
    write_csv_tables(res, out / "csv")
    _print_summary(res)
    print(f"\nОтчёт: {out / 'report.html'}\nДанные: {out / 'results.json'}, {out / 'csv'}")
    if not a.no_viewer:
        from .viewer import write_viewer
        write_viewer(ac, out / "viewer.html")
        print(f"3D-обтекание: {out / 'viewer.html'}")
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


def cmd_airfoil(a):
    from .panel2d import solve_airfoil
    print(f"NACA {a.code}, Re = {a.re:.2e}, M = {a.mach}")
    print(f"{'α, °':>6} {'cl':>8} {'cm¼':>8} {'cd':>8} {'Cp min':>8} {'M крит':>7}")
    for al in a.alpha:
        r = solve_airfoil(a.code, al, a.panels, a.re, a.mach)
        print(f"{al:6.1f} {r.cl:8.4f} {r.cm_c4:8.4f} {r.cd_profile:8.5f} {r.cp_min:8.3f} {r.mach_crit:7.3f}")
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="aerocalc", description="AeroCalc — расчёт характеристик самолёта")
    p.add_argument("--version", action="version", version=f"AeroCalc {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze", help="полный расчёт самолёта")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="out")
    s.add_argument("--modules", help="через запятую: " + ",".join(ALL_MODULES))
    s.add_argument("--no-viewer", action="store_true", help="не строить 3D-просмотр обтекания")
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("flow", help="3D-обтекание: давление на элементах, линии тока, интерактивный просмотр")
    s.add_argument("aircraft")
    s.add_argument("-o", "--output", default="flow")
    s.add_argument("--alpha", type=float, nargs="+", help="углы атаки, ° (по умолчанию крейсерский и +6°)")
    s.add_argument("--mach", type=float, help="число Маха (по умолчанию крейсерское)")
    s.add_argument("--lines", type=int, default=70, help="число линий тока")
    s.set_defaults(func=cmd_flow)

    s = sub.add_parser("model-info", help="геометрические характеристики 3D-модели STL/OBJ")
    s.add_argument("file")
    s.add_argument("--units", default="m", choices=["m", "mm", "cm", "in", "ft"])
    s.set_defaults(func=cmd_model_info)

    s = sub.add_parser("airfoil", help="2D панельный расчёт профиля NACA 4-digit")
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
    except (ValueError, FileNotFoundError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
