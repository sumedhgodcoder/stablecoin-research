"""Unit tests. Run: python -m tests.test_model  (or via main.py --test)"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import (PAR, population, calib1, equil, sorting_stats,
                   T_demand, Ew, concentration)

P = dict(PAR); P["N"] = 8000


def _b(**kw):
    ag = population(P, **kw)
    return ag, calib1(ag, P, nit=26)


def test_adoption_bounds():
    ag, cb = _b(); x, S = equil(ag, P, cb, pi_e=0.55)
    assert x.min() >= 0.0 and x.max() <= 1.0 and 0.0 <= S <= 1.0


def test_fixed_point_multiple_starts():
    ag, cb = _b()
    _, S1 = equil(ag, P, cb, pi_e=0.55, S_init=0.01)
    _, S2 = equil(ag, P, cb, pi_e=0.55, S_init=0.40)
    assert abs(S1 - S2) < 1e-6


def test_identity_exact():
    """Proposition 1: T = 1 - S - beta to machine precision."""
    ag, cb = _b()
    for pe in (0.30, 0.55, 0.90):
        x, _ = equil(ag, P, cb, pi_e=pe)
        assert abs(T_demand(ag, x) - sorting_stats(ag, x)["T_identity"]) < 1e-12


def test_factorisation():
    """Corollary 1: beta = rho * CV * sd_x."""
    ag, cb = _b(); x, _ = equil(ag, P, cb, pi_e=0.55)
    st = sorting_stats(ag, x)
    assert abs(st["beta"] - st["rho"] * st["CV"] * st["sd_x"]) < 1e-10


def test_zero_sorting_permutation():
    ag, cb = _b(permute_chi=True); x, S = equil(ag, P, cb, pi_e=0.55)
    assert abs(T_demand(ag, x) - (1 - S)) < 0.01
    assert abs(sorting_stats(ag, x)["beta"]) < 0.01


def test_zero_sorting_zero_loadings():
    """Independent check: both channel loadings zero."""
    ag, cb = _b(rho_is=0.0, rho_bs=0.0); x, S = equil(ag, P, cb, pi_e=0.55)
    assert abs(sorting_stats(ag, x)["beta"]) < 0.02


def test_positive_sorting():
    ag, cb = _b(); x, S = equil(ag, P, cb, pi_e=0.55)
    assert sorting_stats(ag, x)["beta"] > 0 and T_demand(ag, x) < 1 - S


def test_negative_sorting_reversal():
    """Needs BOTH high omega_BS and negative lambda."""
    ag, cb = _b(omega_bs=1.0, lam=-0.9); x, S = equil(ag, P, cb, pi_e=0.55)
    assert sorting_stats(ag, x)["beta"] < 0 and T_demand(ag, x) > 1 - S


def test_independent_leverage_cannot_reverse():
    """Key structural claim: at lambda=0 the balance-sheet channel dilutes
    but cannot flip the sign, even at omega_BS = 1."""
    ag, cb = _b(omega_bs=1.0, lam=0.0); x, _ = equil(ag, P, cb, pi_e=0.55)
    assert sorting_stats(ag, x)["beta"] >= -0.02


def test_concentration_in_unit_interval():
    ag, cb = _b(); x, _ = equil(ag, P, cb, pi_e=0.55)
    c = concentration(ag, x)
    assert 0.0 <= c <= 1.0
