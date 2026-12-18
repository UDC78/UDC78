"""Профили: NACA 4/5, база UIUC, файлы .dat, вязкие поляры (NeuralFoil), каталог и выбор профиля для крыла."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from aerocalc.airfoils import Airfoil, database, get_airfoil, parse_dat, search
from aerocalc.model import Aircraft

EX = Path(__file__).resolve().parent.parent / "examples"


def test_naca4_matches_formula():
    x, y = get_airfoil("2412").coords(60)
    assert len(x) == 121 and x[0] == pytest.approx(1) and x[60] == pytest.approx(0) and x[-1] == pytest.approx(1)
    xc = 0.5 * (1 - np.cos(np.linspace(0, math.pi, 61)))
    yt = 0.6 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4)
    assert (y[60:][1:-1] > y[:61][::-1][1:-1]).all()                    # верх над низом
    p = get_airfoil("NACA 2412").properties()
    assert p["thickness"] == pytest.approx(0.12, abs=2e-3) and p["camber"] == pytest.approx(0.02, abs=1e-4)
    assert p["x_camber"] == pytest.approx(0.4, abs=0.01)
    assert 2 * yt.max() == pytest.approx(0.12, abs=1e-3)


def test_naca5_against_uiuc_coordinates():
    a = get_airfoil("23012")
    pr = a.properties()
    assert pr["camber"] == pytest.approx(0.0183, abs=5e-4) and pr["x_camber"] == pytest.approx(0.15, abs=0.01)
    d = database()["naca23012"]
    from aerocalc.airfoils import database_x
    x = np.linspace(0.05, 0.95, 30)
    X = database_x()
    zc = np.interp(x, X, 0.5 * (np.array(d["yu"]) + np.array(d["yl"])))
    assert np.abs(zc - a.camber(x)[0]).max() < 4e-3
    r = get_airfoil("23112").camber(np.array([0.95]))[0]                 # обратная кривизна: хвост поднят меньше
    assert r[0] > get_airfoil("23012").camber(np.array([0.95]))[0][0] - 0.01


def test_database_names_and_search():
    assert len(database()) > 2000
    assert get_airfoil("CLARK Y").name == "clarky"
    assert get_airfoil("NACA 64-212").name == "n64212"                  # 6-я серия — из базы
    assert get_airfoil("naca64a010").source == "database"
    rows = search("", 0.11, 0.13, 0.02, 0.05, limit=0)
    assert rows and all(0.11 <= r["thickness"] <= 0.13 and 0.02 <= r["camber"] <= 0.05 for r in rows)
    with pytest.raises(ValueError):
        get_airfoil("нет-такого-профиля")


def test_dat_selig_and_lednicer(tmp_path):
    a = get_airfoil("e387")
    f = tmp_path / "my.dat"
    f.write_text(a.dat_text(), encoding="utf-8")
    b = get_airfoil(str(f))
    x = np.linspace(0.02, 0.98, 25)
    assert np.abs(a.thickness(x) - b.thickness(x)).max() < 1e-4
    pts = a.points()
    i = int(np.argmin(pts[:, 0]))
    up, lo = pts[: i + 1][::-1], pts[i:]
    led = f"E387 LEDNICER\n{len(up)}. {len(lo)}.\n\n" + "\n".join(f"{p[0]} {p[1]}" for p in up) + "\n\n" + \
        "\n".join(f"{p[0]} {p[1]}" for p in lo) + "\n"
    t, p2 = parse_dat(led)
    c = Airfoil.from_points("led", t, "file", p2)
    assert t == "E387 LEDNICER" and np.abs(a.thickness(x) - c.thickness(x)).max() < 1e-4
    # повёрнутый и растянутый контур нормируется к хорде 1
    ang = math.radians(7)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    d = Airfoil.from_points("rot", "", "file", 3.0 * pts @ R.T + [0.5, 0.2])
    assert np.abs(a.thickness(x) - d.thickness(x)).max() < 2e-4


def test_neuralfoil_port_matches_reference():
    from aerocalc.neuralfoil import airfoil_aero, kulfan_coordinates, kulfan_parameters
    a = get_airfoil("clarky")
    kp = kulfan_parameters(a.points())
    fit = kulfan_coordinates(kp, 120)
    up = fit[:120][::-1]
    assert np.abs(np.interp(a.x, up[:, 0], up[:, 1]) - a.yu).max() < 2e-3      # CST-аппроксимация контура
    r = airfoil_aero("clarky", [-4.0, 4.0, 12.0], 2e5)
    # эталон — исходный NeuralFoil 0.3.3 (aerosandbox), модель xlarge
    assert r["cl"] == pytest.approx([-0.0569, 0.83437, 1.38023], abs=1e-3)
    assert r["cd"] == pytest.approx([0.017157, 0.011609, 0.030677], rel=1e-3)
    assert r["cm"] == pytest.approx([-0.08898, -0.081, -0.03391], abs=1e-3)
    assert (r["confidence"] > 0.9).all()
    # симметричный профиль: Cl(−α) = −Cl(α), Cm ≈ 0
    s = airfoil_aero("0012", [-5.0, 5.0], 1e6)
    assert s["cl"][0] == pytest.approx(-s["cl"][1], abs=1e-6) and abs(s["cm"][1]) < 0.02


def test_viscous_polar_reynolds_trend():
    from aerocalc.neuralfoil import viscous_polar
    lo, hi = viscous_polar("e387", 1e5), viscous_polar("e387", 1e6)
    assert hi["ld_max"] > lo["ld_max"] and hi["cd_min"] < lo["cd_min"]          # сопротивление трения падает с Re
    assert 5.0 < hi["cl_alpha_per_rad"] < 7.0 and -5 < hi["alpha0_deg"] < -2


def test_catalog_and_commands(tmp_path):
    from aerocalc.airfoil_catalog import catalog_html, compare_html, info_html, ranked
    from aerocalc.cli import main
    rows = ranked("", 0.10, 0.14, 0.0, 0.06, 5e5, "ld", 10)
    assert len(rows) == 10 and rows[0]["ld_max"] >= rows[-1]["ld_max"]
    assert "Скачать .dat" in info_html("clarky", (2e5,))
    assert "Сравнение профилей" in compare_html(["clarky", "2412"], 2e5)
    h = catalog_html()
    assert "Каталог профилей" in h and '"clarky"' in h and len(h) < 6e6
    src = tmp_path / "la.json"
    src.write_text((EX / "light_aircraft.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["airfoil-use", str(src), "s1223"]) == 0
    w = json.loads(src.read_text(encoding="utf-8"))["wing"]
    assert w["airfoil"] == "s1223" and w["thickness_ratio"] == pytest.approx(0.121, abs=2e-3) and w["airfoil_clmax"] > 2.0
    ac = Aircraft.load(src)
    assert ac.validate() == [] or all("thickness" not in x for x in ac.validate())


def test_database_airfoil_in_full_analysis():
    from aerocalc.analysis import run_analysis
    from aerocalc.report import build_html
    ac = Aircraft.load(EX / "light_aircraft.json")
    ac.wing.airfoil, ac.wing.thickness_ratio = "clarky", 0.117
    r = run_analysis(ac, ["aero", "airfoil", "stability"])
    assert r["airfoil"]["name"] == "clarky" and len(r["airfoil"]["viscous"]) == 2
    assert 1.5 < r["airfoil"]["viscous"][0]["cl_max"] < 2.0
    assert "Профиль крыла: clarky" in build_html(r)
    base = run_analysis(Aircraft.load(EX / "light_aircraft.json"), ["aero"])
    assert r["aero"]["airfoil_alpha0_deg"] < base["aero"]["airfoil_alpha0_deg"]              # Clark Y кривее NACA 2415
