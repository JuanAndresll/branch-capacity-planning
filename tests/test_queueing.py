import math

import numpy as np
import pytest

from src.queueing import erlang_c, required_agents, service_level, simulate_day


def test_erlang_c_known_values():
    assert erlang_c(1, 0.5) == pytest.approx(0.5)          # M/M/1: P(esperar) = rho
    assert erlang_c(2, 1.0) == pytest.approx(1 / 3)        # valor de tabla
    assert erlang_c(3, 3.0) == 1.0                         # sistema inestable


def test_service_level_mm1_closed_form():
    lam, s, t = 6.0, 6.0, 10.0                             # rho = 0.6
    rho = lam * s / 60
    expected = 1 - rho * math.exp(-(1 - rho) * t / s)
    assert service_level(lam, s, 1, t) == pytest.approx(expected)


def test_required_agents_meets_target_and_is_monotonic():
    prev = 0
    for lam in [5, 15, 30, 45, 60]:
        c = required_agents(lam, 6.0)
        assert service_level(lam, 6.0, c) >= 0.80
        assert c >= prev
        prev = c
    # con un asesor menos no se cumpliría el objetivo (o se rompe la ocupación máxima)
    c = required_agents(45, 6.0)
    a = 45 * 6.0 / 60
    assert service_level(45, 6.0, c - 1) < 0.80 or a / (c - 1) > 0.88


def test_simulation_matches_erlang_c_in_steady_state():
    rng = np.random.default_rng(0)
    lam, s, c = 30, 6.0, 5                                 # a = 3 erlangs, rho = 0.6
    over = served = 0
    for _ in range(150):
        r = simulate_day([rng.poisson(lam) for _ in range(8)], [c] * 8, s, rng, cv=1.0)
        over += r["over_threshold"]
        served += r["customers"]
    sim_sl = 1 - over / served
    assert sim_sl == pytest.approx(service_level(lam, s, c), abs=0.04)


def test_staff_changes_do_not_lose_customers():
    rng = np.random.default_rng(1)
    arrivals = [20, 40, 40, 20]
    r = simulate_day(arrivals, [2, 5, 5, 2], 6.0, rng)
    assert r["customers"] == sum(arrivals)
