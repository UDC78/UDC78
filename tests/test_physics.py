"""Верификация расчётных ядер по аналитическим/эталонным решениям."""
import math

import numpy as np
import pytest

from aerocalc.atmosphere import isa
from aerocalc.geometry import Planform, zero_lift_angle
from aerocalc.panel2d import critical_mach, solve_airfoil
from aerocalc.structures import BeamModel, beam_matrices, solve_modes, solve_static
from aerocalc.vlm import VLM


def test_isa_reference_points():
    a = isa(0)
    assert a.T == pytest.approx(288.15)
    assert a.rho == pytest.approx(1.225, rel=1e-3)
    assert a.a == pytest.approx(340.29, rel=1e-3)
    b = isa(11000)
    assert b.T == pytest.approx(216.65, rel=1e-6)
    assert b.p == pytest.approx(22632, rel=1e-3)
    assert isa(20000).p == pytest.approx(5474.9, rel=1e-3)


def test_panel_symmetric_airfoil():
    assert abs(solve_airfoil("0012", 0).cl) < 1e-6
    # невязкий панельный метод для NACA 0012 при 5°: cl ≈ 0.60 (≈ 1.1 · 2πα)
    assert solve_airfoil("0012", 5).cl == pytest.approx(0.60, abs=0.02)


def test_panel_cambered_airfoil():
    r = solve_airfoil("2412", 0)
    assert r.cl == pytest.approx(0.255, abs=0.01)
    assert r.cm_c4 == pytest.approx(-0.053, abs=0.005)
    # тонкий профиль: α0 2412 ≈ −2.08°
    assert math.degrees(zero_lift_angle("2412")) == pytest.approx(-2.08, abs=0.05)


def test_critical_mach_monotonic():
    assert critical_mach(-0.5) > critical_mach(-1.0) > critical_mach(-2.0)


def test_vlm_rectangular_wing():
    v = VLM(Planform(8, 8, 1.0, 0), "0012", 40, 4)
    cla, a0, _, _ = v.lift_slope()
    assert cla == pytest.approx(4.65, abs=0.1)        # теория несущей поверхности
    assert abs(a0) < 1e-9
    assert 0.95 < v.solve(5).e < 0.99


def test_vlm_near_elliptic_loading():
    v = VLM(Planform(20, 14, 0.4, 0), "0012", 40, 2)
    assert v.solve(4).e > 0.98


def test_fem_cantilever_static_and_modes():
    L, EI, GJ, m, I = 2.0, 1e5, 5e4, 10.0, 0.1
    n = 20
    b = BeamModel(np.linspace(0, L, n + 1), np.full(n, EI), np.full(n, GJ), np.full(n, m), np.full(n, I))
    K, M = beam_matrices(b)
    F = np.zeros(3 * (n + 1))
    F[-3], F[-1] = 1000.0, 100.0
    u = solve_static(K, F)
    assert u[-3] == pytest.approx(1000 * L**3 / (3 * EI), rel=1e-6)
    assert u[-1] == pytest.approx(100 * L / GJ, rel=1e-6)
    modes = solve_modes(K, M, 3)
    f1 = 1.875104**2 * math.sqrt(EI / m) / (2 * math.pi * L**2)
    assert modes[0]["type"] == "изгиб"
    assert modes[0]["freq_hz"] == pytest.approx(f1, rel=1e-3)
    ft = math.sqrt(GJ / I) / (4 * L)
    tors = [x for x in modes if x["type"] == "кручение"][0]
    assert tors["freq_hz"] == pytest.approx(ft, rel=2e-3)


def test_theodorsen_limits():
    from aerocalc.flutter import theodorsen
    assert abs(theodorsen(1e-4) - 1) < 0.01
    assert abs(theodorsen(50.0) - 0.5) < 0.01
    c = theodorsen(0.2)                              # точно F = 0.7276, G = -0.1886; аппроксимация Джонса ±2 %
    assert c.real == pytest.approx(0.7276, abs=0.02) and c.imag == pytest.approx(-0.1886, abs=0.01)


def _fighter():
    from pathlib import Path
    from aerocalc.model import Aircraft
    return Aircraft.load(Path(__file__).resolve().parent.parent / "examples" / "fighter.json")


def test_afterburning_engine_deck():
    from aerocalc.propulsion import Engine
    ac = _fighter()
    e = Engine(ac)
    t0 = e.thrust(0.0, 0.0, "max")
    assert t0 == pytest.approx(e.static_thrust_sl(), rel=1e-6)
    assert e.thrust(0.0, 0.0, "mil") < t0
    assert e.thrust(250.0, 11000.0, "max") < e.thrust(250.0, 0.0, "max")
    assert e.tsfc(250.0, 0.0, "max") > e.tsfc(250.0, 0.0, "mil")


def test_supersonic_drag_rise():
    from aerocalc.aerodynamics import Aerodynamics
    a = Aerodynamics(_fighter())
    cd = [a.cd(0.2, m, 11000.0) for m in (0.6, 1.05, 1.6)]
    assert cd[1] > 1.5 * cd[0]                       # волновой кризис
    assert a.k_factor(mach=1.6) > a.k_factor(mach=0.6)   # рост индуктивного сопротивления на сверхзвуке
    assert a.cl_alpha(1.6) < a.cl_alpha(0.9)


def test_flying_quality_levels():
    from aerocalc.dynamics import level_dutch, level_short_period
    assert level_short_period(0.7, 1.0, "A") == 1
    assert level_short_period(0.1, 1.0, "A") > 1
    assert level_dutch(0.4, 2.0, "IV", "A") == 1
    assert level_dutch(-0.05, 2.0, "IV", "A") > 2


def test_source_panel_sphere():
    """3D-панельный метод источников: сфера, Cp = 1 − 9/4·sin²θ."""
    from aerocalc.flow3d import SourcePanels
    from aerocalc.mesh import body_of_revolution
    sp = body_of_revolution(-1, lambda xi: math.sqrt(max(1 - (2 * xi - 1) ** 2, 0)), 2.0, 30, 28)
    S = SourcePanels([sp])
    Vt = S.solve(np.tile([1.0, 0, 0], (len(S.c), 1)))
    cp = 1 - (Vt**2).sum(1)
    th = np.arccos(np.clip(S.c[:, 0] / np.linalg.norm(S.c, axis=1), -1, 1))
    exact = 1 - 2.25 * np.sin(th) ** 2
    assert np.sqrt(((cp - exact) ** 2).mean()) < 0.03
    assert cp.min() == pytest.approx(-1.25, abs=0.05)


def test_mesh_io_and_properties(tmp_path):
    from aerocalc.mesh import body_of_revolution, load_mesh, save_obj, save_stl
    cyl = body_of_revolution(0, lambda xi: 0.5 if 0.02 < xi < 0.98 else 0.1, 10.0, 80, 48)
    for name, fn in (("a.stl", lambda p: save_stl(cyl, p)), ("b.stl", lambda p: save_stl(cyl, p, binary=False)),
                     ("c.obj", lambda p: save_obj(cyl, p))):
        fn(tmp_path / name)
        m = load_mesh(tmp_path / name)
        assert m.is_closed() and len(m.faces) == len(cyl.faces)
        pr = m.properties()
        assert pr["volume_m3"] == pytest.approx(cyl.volume(), rel=1e-4)
        assert pr["max_section_area_m2"] == pytest.approx(math.pi * 0.25, rel=0.02)
    mm = load_mesh(tmp_path / "a.stl", units="mm")
    assert mm.properties()["length_m"] == pytest.approx(0.01, rel=1e-3)
    with pytest.raises(ValueError):
        load_mesh(b"garbage", "stl")


def test_lattice_matches_vlm():
    from pathlib import Path
    from aerocalc.aerodynamics import Aerodynamics
    from aerocalc.flow3d import FlowModel
    from aerocalc.model import Aircraft
    ac = Aircraft.load(Path(__file__).resolve().parent.parent / "examples" / "bizjet.json")
    aero = Aerodynamics(ac)
    fm = FlowModel(ac, aero)
    r = fm.solve(4.0, streamlines=False, bodies=False)
    assert r["CL_wing"] == pytest.approx(aero.vlm.solve(4.0).CL, rel=0.03)
    assert r["CL_htail"] > 0


def test_airfoil_basis_and_field():
    from aerocalc.panel2d import airfoil_basis, alpha_for_cl, flow_field
    b = airfoil_basis("2412")
    a = math.degrees(float(alpha_for_cl(b, 0.8)))
    assert solve_airfoil("2412", a).cl == pytest.approx(0.8, abs=0.02)
    U, V, cp, _ = flow_field("2412", 4.0, np.array([0.5, -1.0, 0.3]), np.array([0.0, 0.0, 0.1]))
    assert math.isnan(U[0]) and not math.isnan(U[1]) and U[2] > 1.0     # внутри / вне / над профилем
