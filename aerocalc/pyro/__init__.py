"""Расчёт пиротехнического (ракетного) старта самолёта/БЛА.

    from aerocalc.pyro import PyroConfig, run_pyro
    res = run_pyro(PyroConfig.load("examples/pyro_uav.json"))
"""
from .analysis import run_pyro
from .config import PyroConfig, config_from_aircraft
from .motor import motor_curve
from .sim import Simulator, case_trajectory

__all__ = ["PyroConfig", "config_from_aircraft", "run_pyro", "motor_curve", "Simulator", "case_trajectory"]
