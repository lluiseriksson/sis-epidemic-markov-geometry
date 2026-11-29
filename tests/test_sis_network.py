"""Unit tests for all four theorems of Track S (ARR-2026-352ESGYHXQ9Y0VDJ)."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_all import verify_all

RES = verify_all()


def test_theorem_2_1_subcritical_and_thompson() -> None:
    t2 = RES["theorem_2_1"]
    assert t2["n_checks"] == 75
    assert t2["max_sub_viol"] == 0.0
    assert t2["max_env_viol"] == 0.0
    assert t2["max_thomp_nl_viol"] == 0.0
    assert t2["max_thomp_lin_viol"] == 0.0


def test_theorem_3_1_markov_factorization_and_sensitivity() -> None:
    t3 = RES["theorem_3_1"]
    assert t3["n_checks"] == 75
    assert t3["max_fac_err"] < 1e-12
    assert t3["max_absc_viol"] == 0.0
    assert t3["max_sens_err"] < 1e-7
    assert t3["max_cons_err"] < 1e-12
    assert t3["max_elast_viol"] == 0.0


def test_theorem_4_1_volterra_kl_lyapunov() -> None:
    t4 = RES["theorem_4_1"]
    assert t4["n_checks"] == 60
    assert t4["max_vdot_err"] < 1e-12
    assert t4["max_vexp_viol"] == 0.0


def test_theorem_5_1_green_kubo_hessian_and_convexity() -> None:
    t5 = RES["theorem_5_1"]
    assert t5["n_checks"] == 60
    assert t5["max_grad_err"] < 1e-8
    assert t5["max_hess_err"] < 1e-4
    assert t5["min_hess_eig"] > -1e-12
    assert t5["max_lb_viol"] == 0.0
