"""Экспорт в ANSYS: геометрия (STL, координаты сечений, профиль), журнал Fluent
(внешнее обтекание, SST k-ω, дальнее поле, серия углов атаки), макрос APDL
для ANSYS Mechanical (балочная модель кессона BEAM188 + MASS21, статика + модальный
анализ) и таблицы нагрузок CSV для Workbench External Data.

ANSYS не запускается из программы: формируются входные файлы для лицензированной
установки заказчика. Синтаксис TUI-команд Fluent зависит от версии — перед
пакетным запуском проверьте журнал в интерактивном режиме.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .atmosphere import isa
from .geometry import wing_sections
from .model import Aircraft, cruise_speed
from .structures import box_section


def airfoil_file_name(code: str) -> str:
    from .airfoils import get_airfoil
    return re.sub(r"[^\w\-]+", "_", get_airfoil(code).name).strip("_").lower() + ".dat"


def write_airfoil_dat(code: str, path: Path, n: int = 100):
    from .airfoils import get_airfoil
    path.write_text(get_airfoil(code).dat_text(n), encoding="utf-8")


def _tri_normal(a, b, c):
    n = np.cross(b - a, c - a)
    L = np.linalg.norm(n)
    return n / L if L > 0 else n


def wing_triangles(ac: Aircraft, aero, n_sections=16, n_af=60):
    secs = wing_sections(aero.pf, ac.wing.airfoil, n_sections, n_af, ac.wing.incidence_deg)
    tris = []
    for s0, s1 in zip(secs[:-1], secs[1:]):
        for i in range(len(s0) - 1):
            tris.append((s0[i], s1[i], s1[i + 1]))
            tris.append((s0[i], s1[i + 1], s0[i + 1]))
    for sec, flip in ((secs[0], True), (secs[-1], False)):        # заглушки корня/конца
        c = sec[:-1].mean(0)
        for i in range(len(sec) - 1):
            t = (c, sec[i + 1], sec[i]) if flip else (c, sec[i], sec[i + 1])
            tris.append(t)
    return secs, tris


def write_stl(tris, path: Path, name="wing"):
    out = [f"solid {name}"]
    for a, b, c in tris:
        n = _tri_normal(a, b, c)
        out.append(f" facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n  outer loop")
        for p in (a, b, c):
            out.append(f"   vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}")
        out.append("  endloop\n endfacet")
    out.append(f"endsolid {name}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_sections_txt(secs, path: Path):
    """Формат DesignModeler «3D Curve»: group point x y z."""
    lines = ["# AeroCalc: сечения полуконсоли, м. Group Point X Y Z"]
    for g, sec in enumerate(secs, 1):
        for i, p in enumerate(sec, 1):
            lines.append(f"{g} {i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def fluent_journal(ac: Aircraft, aero, alphas=(0, 2, 4, 6, 8, 10, 12)) -> str:
    op = ac.operations
    h = op.cruise_altitude_m
    at = isa(h)
    V = cruise_speed(ac)
    M = V / at.a
    pf = aero.pf
    solver = "density-based-implicit" if M > 0.4 else "pressure-based"
    L = [
        f"; AeroCalc → ANSYS Fluent: {ac.name}",
        f"; Режим: H = {h:.0f} м, M = {M:.3f}, V = {V:.1f} м/с, T = {at.T:.2f} K, p = {at.p:.1f} Па",
        "; Сетка: полуконсоль wing_halfspan.stl + плоскость симметрии y=0 + дальнее поле (≥ 20 САХ),",
        ";        Fluent Meshing (Watertight Geometry), призматический слой y+ ≈ 1.",
        "; Имена зон: wing, symmetry, farfield. Проверьте порядок аргументов TUI для своей версии.",
        '/file/read-case "wing_halfspan.msh.h5"',
        f"/define/models/solver/{solver} yes",
        "/define/models/energy yes",
        "/define/models/viscous/kw-sst yes",
        "/define/materials/change-create air air yes ideal-gas no no yes sutherland "
        "three-coefficient-method 1.716e-05 273.11 110.56 no no no",
        "/define/operating-conditions/operating-pressure 0",
        f"/report/reference-values/area {pf.S / 2:.6f}",
        f"/report/reference-values/length {pf.mac:.6f}",
        f"/report/reference-values/density {at.rho:.6f}",
        f"/report/reference-values/velocity {V:.4f}",
        f"/report/reference-values/pressure {at.p:.2f}",
        f"/report/reference-values/temperature {at.T:.3f}",
    ]
    for a in alphas:
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        tag = f"a{a:+.1f}".replace("+", "p").replace("-", "m").replace(".", "_")
        L += [
            f"; ---------- α = {a}°",
            f"/define/boundary-conditions/pressure-far-field farfield no {at.p:.2f} no {M:.4f} "
            f"no {at.T:.3f} no {ca:.6f} no 0 no {sa:.6f} no no yes 5 10",
            f"/solve/report-definitions/add cl_{tag} lift force-vector {-sa:.6f} 0 {ca:.6f} "
            "thread-names wing () quit",
            f"/solve/report-definitions/add cd_{tag} drag force-vector {ca:.6f} 0 {sa:.6f} "
            "thread-names wing () quit",
            f"/solve/report-definitions/add cm_{tag} moment mom-center {pf.x_ac:.4f} 0 0 "
            "mom-axis 0 1 0 thread-names wing () quit",
            "/solve/initialize/hyb-initialization",
            "/solve/iterate 3000",
            f'/report/forces/wall-forces yes {ca:.6f} 0 {sa:.6f} yes "forces_{tag}.txt"',
            f'/file/write-case-data "wing_{tag}.cas.h5"',
        ]
    L.append("/exit yes")
    return "\n".join(L) + "\n"


def apdl_macro(ac: Aircraft, aero, fem: dict) -> str:
    st = ac.structure
    mat = st.material
    sec = fem["section"]
    y = np.array(sec["y_m"])
    x = np.array(sec["x_ea_m"])
    crit = next(c for c in fem["cases"] if c["name"] == fem["critical_case"])
    Fz, Tq = crit["nodal_Fz_N"], crit["nodal_T_Nm"]
    mass = fem["nodal_mass_kg"]
    sw = math.radians(fem["elastic_axis_sweep_deg"])
    L = [
        f"! AeroCalc → ANSYS Mechanical APDL: {ac.name}",
        f"! Балочная модель кессона крыла (полуконсоль), расчётный случай: {crit['name']}",
        f"! Перегрузка n = {crit['n']:.3f} (эксплуатационная), коэффициент безопасности {st.safety_factor}",
        "! Единицы СИ (м, Н, кг, Па). Ось X — назад, Y — по размаху, Z — вверх.",
        "FINISH", "/CLEAR,NOSTART", "/TITLE,AeroCalc wing box beam model",
        "/PREP7",
        "ET,1,BEAM188", "KEYOPT,1,3,2              ! квадратичная интерполяция по длине",
        "ET,2,MASS21", "KEYOPT,2,3,2              ! 3D масса без инерции вращения",
        f"MP,EX,1,{mat.E:.6e}", f"MP,PRXY,1,{mat.nu}",
        "MP,DENS,1,1e-6                ! масса задана элементами MASS21 (как в модели AeroCalc)",
    ]
    n = len(y)
    for i in range(n):
        L.append(f"N,{i + 1},{x[i]:.6f},{y[i]:.6f},0")
        L.append(f"N,{1000 + i + 1},{x[i]:.6f},{y[i]:.6f},1     ! ориентационный узел")
    pf = aero.pf
    for e in range(n - 1):
        ym = 0.5 * (y[e] + y[e + 1])
        c = float(pf.chord(ym))
        q = box_section(ac, c, ym / pf.semi)
        Izz = 2 * q["tw"] * q["h"] * (q["w"] / 2) ** 2 + 2 * q["ts"] * st.stringer_factor * q["w"] ** 3 / 12
        L += [f"SECTYPE,{e + 1},BEAM,ASEC",
              f"SECDATA,{q['area']:.6e},{q['I']:.6e},0,{Izz:.6e},0,{q['J']:.6e}",
              f"TYPE,1 $ MAT,1 $ SECNUM,{e + 1}",
              f"E,{e + 1},{e + 2},{1000 + e + 1}"]
    for i in range(n):
        if mass[i] > 0:
            L += [f"R,{100 + i},{mass[i]:.4f},{mass[i]:.4f},{mass[i]:.4f}",
                  f"TYPE,2 $ REAL,{100 + i}", f"E,{i + 1}"]
    L += ["D,1,ALL,0                    ! заделка в корне"]
    for i in range(1, n):
        L.append(f"F,{i + 1},FZ,{Fz[i]:.3f}")
        L.append(f"F,{i + 1},MX,{Tq[i] * math.sin(sw):.3f}")
        L.append(f"F,{i + 1},MY,{Tq[i] * math.cos(sw):.3f}")
    L += ["FINISH", "/SOLU", "ANTYPE,STATIC", "SOLVE", "FINISH",
          "/POST1", "SET,LAST", "PRNSOL,U,Z", "ETABLE,MY_I,SMISC,2", "ETABLE,SMAX,NMISC,1",
          "PRETAB,MY_I,SMAX", "FINISH",
          "! ---------- модальный анализ",
          "/SOLU", "ANTYPE,MODAL", "FDELE,ALL,ALL", "MODOPT,LANB,6", "MXPAND,6", "SOLVE", "FINISH",
          "/POST1", "SET,LIST", "FINISH",
          f"! Контроль AeroCalc: прогиб конца {crit['tip_deflection_m']:.4f} м, "
          f"f1 изгиб {fem['f_bending1_hz']:.3f} Гц, f1 кручение {fem['f_torsion1_hz']:.3f} Гц"]
    return "\n".join(L) + "\n"


def write_loads_csv(fem: dict, path: Path):
    sec = fem["section"]
    lines = ["case,node,x_m,y_m,Fz_N,T_Nm,mass_kg"]
    for c in fem["cases"]:
        for i, (x, y) in enumerate(zip(sec["x_ea_m"], sec["y_m"])):
            lines.append(f"{c['name']},{i + 1},{x:.5f},{y:.5f},{c['nodal_Fz_N'][i]:.3f},"
                         f"{c['nodal_T_Nm'][i]:.3f},{fem['nodal_mass_kg'][i]:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_ansys(ac: Aircraft, aero, fem: dict, outdir: str | Path) -> list[str]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    p = out / airfoil_file_name(ac.wing.airfoil)
    write_airfoil_dat(ac.wing.airfoil, p)
    files.append(p)
    secs, tris = wing_triangles(ac, aero)
    p = out / "wing_halfspan.stl"
    write_stl(tris, p)
    files.append(p)
    p = out / "wing_sections_designmodeler.txt"
    write_sections_txt(secs, p)
    files.append(p)
    p = out / "fluent_wing.jou"
    p.write_text(fluent_journal(ac, aero), encoding="utf-8")
    files.append(p)
    p = out / "mechanical_wing_beam.mac"
    p.write_text(apdl_macro(ac, aero, fem), encoding="utf-8")
    files.append(p)
    p = out / "wing_loads.csv"
    write_loads_csv(fem, p)
    files.append(p)
    from .mesh import aircraft_meshes, components_meshes, save_stl
    full = aircraft_meshes(ac, aero) + components_meshes(ac)
    p = out / "aircraft_full.stl"
    save_stl(full, p)
    files.append(p)
    p = out / "README_ANSYS.txt"
    p.write_text(
        "Пакет данных AeroCalc для ANSYS\n"
        "================================\n"
        "1. CFD (Fluent): импортируйте wing_halfspan.stl в Fluent Meshing (Watertight Geometry),\n"
        "   создайте полусферу дальнего поля радиусом ≥ 20 САХ и плоскость симметрии y=0,\n"
        "   назовите зоны wing / symmetry / farfield, сохраните wing_halfspan.msh.h5,\n"
        "   затем: fluent 3ddp -g -t8 -i fluent_wing.jou\n"
        "   Сравните CL(α), CD(α) с результатами AeroCalc (VLM + поляра).\n"
        "2. Прочность (Mechanical APDL): ansys -b -i mechanical_wing_beam.mac -o wing.out\n"
        "   Балочная модель воспроизводит МКЭ AeroCalc; результаты (прогиб, частоты) указаны\n"
        "   в конце макроса для контроля. Для детальной оболочечной модели используйте\n"
        "   wing_sections_designmodeler.txt (SpaceClaim/DesignModeler) и wing_loads.csv\n"
        "   (Workbench → External Data → Force/Moment по узлам упругой оси).\n"
        f"3. Профиль: {airfoil_file_name(ac.wing.airfoil)} (формат Selig) — для 2D-расчёта в Fluent.\n"
        "4. aircraft_full.stl — поверхность всего самолёта (крыло, оперение, фюзеляж, гондолы и\n"
        "   импортированные 3D-модели из блока components) для расчёта полной компоновки во Fluent.\n"
        "   Поверхности оперения и подвесных элементов — отдельные оболочки: в Fluent Meshing\n"
        "   объедините их (Wrap / Share Topology) перед построением объёмной сетки.\n",
        encoding="utf-8")
    files.append(p)
    return [str(f) for f in files]
