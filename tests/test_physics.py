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
