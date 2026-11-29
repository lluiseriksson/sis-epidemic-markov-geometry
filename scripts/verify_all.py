"""Exhaustive numerical verification of all four theorems of Track S (ARR-2026-352ESGYHXQ9Y0VDJ)."""

from __future__ import annotations

import json
import pathlib
import sys
from math import exp, log

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sis_network import (
    endemic_markov,
    green_kubo_hessian_log_r0,
    next_gen_matrix,
    perron_eigenpair,
    rk4_sis,
    sis_jacobian,
    sis_map,
    sis_rhs,
    solve_endemic,
    thompson_distance,
    volterra_kl,
    volterra_kl_dissipation,
)


def verify_all() -> dict:
    rng = np.random.default_rng(202631)

    # Theorem 2.1: Subcritical exponential decay & Supercritical Thompson contraction + envelope
    max_sub_viol = 0.0
    max_env_viol = 0.0
    max_thomp_nl_viol = 0.0
    max_thomp_lin_viol = 0.0
    n_t2 = 0

    for n in [3, 5, 8]:
        for _ in range(25):
            # Subcritical case R0 in (0.3, 0.85)
            B_raw = rng.exponential(1.0, size=(n, n)) + 0.05
            gamma = rng.uniform(0.5, 2.0, size=n)
            K0 = next_gen_matrix(B_raw, gamma)
            r0_raw, v, _ = perron_eigenpair(K0)
            target_sub = rng.uniform(0.3, 0.85)
            B_sub = B_raw * (target_sub / r0_raw)
            K_sub = next_gen_matrix(B_sub, gamma)
            r0_sub, v_sub, _ = perron_eigenpair(K_sub)
            x0 = rng.uniform(0.05, 0.95, size=n)
            traj = rk4_sis(B_sub, gamma, x0, dt=0.01, steps=200)
            L0 = float(np.dot(v_sub / gamma, traj[0]))
            L_end = float(np.dot(v_sub / gamma, traj[-1]))
            t_end = 2.0
            ub = L0 * exp(-(1.0 - r0_sub) * float(np.min(gamma)) * t_end)
            max_sub_viol = max(max_sub_viol, L_end - ub - 1e-11)

            # Supercritical case R0 in (1.3, 4.0)
            target_sup = rng.uniform(1.3, 4.0)
            B_sup = B_raw * (target_sup / r0_raw)
            K_sup = next_gen_matrix(B_sup, gamma)
            r0_sup, _, w_sup = perron_eigenpair(K_sup)
            x_star, _ = solve_endemic(K_sup)
            x_lo = (1.0 - 1.0 / r0_sup) * w_sup
            r_row = K_sup @ np.ones(n)
            x_hi = np.minimum((1.0 - 1.0 / r0_sup) * (w_sup / float(np.min(w_sup))), r_row / (1.0 + r_row))
            max_env_viol = max(max_env_viol, float(np.max(x_lo - x_star)) - 1e-12, float(np.max(x_star - x_hi)) - 1e-12)

            alpha = float(np.min(x_lo))
            x_a = rng.uniform(x_lo, x_hi)
            x_b = rng.uniform(x_lo, x_hi)
            d_in = thompson_distance(x_a, x_b)
            d_out = thompson_distance(sis_map(K_sup, x_a), sis_map(K_sup, x_b))
            nl_ub = log(exp(d_in) / (1.0 - alpha + alpha * exp(d_in)))
            max_thomp_nl_viol = max(max_thomp_nl_viol, d_out - nl_ub - 1e-13)
            max_thomp_lin_viol = max(max_thomp_lin_viol, d_out - (1.0 - alpha) * d_in - 1e-13)
            n_t2 += 1

    # Theorem 3.1: Endemic Markov factorization, spectral abscissa bounds, M-matrix sensitivity & pi*-conservation
    rng3 = np.random.default_rng(202632)
    max_fac_err = 0.0
    max_absc_viol = 0.0
    max_sens_err = 0.0
    max_cons_err = 0.0
    max_elast_viol = 0.0
    n_t3 = 0

    for n in [3, 5, 7]:
        for _ in range(25):
            B_raw = rng3.exponential(1.0, size=(n, n)) + 0.05
            gamma = rng3.uniform(0.4, 2.2, size=n)
            K0 = next_gen_matrix(B_raw, gamma)
            r0_raw, _, _ = perron_eigenpair(K0)
            B = B_raw * (rng3.uniform(1.4, 3.8) / r0_raw)
            K = next_gen_matrix(B, gamma)
            x_star, _ = solve_endemic(K)
            P_star, pi_star = endemic_markov(K, x_star)
            J = sis_jacobian(B, gamma, x_star)

            # Similarity factorization
            J_sim = (1.0 / x_star)[:, None] * J * x_star[None, :]
            J_ana = -np.diag(gamma / (1.0 - x_star)) @ (np.eye(n) - np.diag(1.0 - x_star) @ P_star)
            max_fac_err = max(max_fac_err, float(np.max(np.abs(J_sim - J_ana))))

            # Spectral abscissa bounds -max(Bx*) <= alpha(J) <= -min(Bx*)
            absc = float(np.max(np.linalg.eigvals(J).real))
            bx = B @ x_star
            max_absc_viol = max(max_absc_viol, absc - (-float(np.min(bx))) - 1e-12, (-float(np.max(bx))) - absc - 1e-12)

            # Sensitivity identity + pi*-conservation
            dB = rng3.normal(scale=0.3, size=(n, n))
            d_ln_g = rng3.normal(scale=0.3, size=n)
            eps = 1e-6
            xp, _ = solve_endemic(next_gen_matrix(B + eps * dB, gamma * np.exp(eps * d_ln_g)))
            xm, _ = solve_endemic(next_gen_matrix(B - eps * dB, gamma * np.exp(-eps * d_ln_g)))
            d_ln_x_num = (np.log(xp) - np.log(xm)) / (2.0 * eps)
            rhs = (1.0 - x_star) * ((dB @ x_star) / bx - d_ln_g)
            d_ln_x_ana = np.linalg.solve(np.eye(n) - np.diag(1.0 - x_star) @ P_star, rhs)
            max_sens_err = max(max_sens_err, float(np.max(np.abs(d_ln_x_num - d_ln_x_ana))))

            lhs_cons = float(np.dot(pi_star * x_star, P_star @ d_ln_x_ana))
            rhs_cons = float(np.dot(pi_star, rhs))
            max_cons_err = max(max_cons_err, abs(lhs_cons - rhs_cons))

            # Uniform recovery elasticity envelope
            el_unif = np.linalg.solve(np.eye(n) - np.diag(1.0 - x_star) @ P_star, 1.0 - x_star)
            lo_e = (1.0 - float(np.max(x_star))) / float(np.max(x_star))
            hi_e = (1.0 - float(np.min(x_star))) / float(np.min(x_star))
            max_elast_viol = max(max_elast_viol, float(np.max(lo_e - el_unif)) - 1e-12, float(np.max(el_unif - hi_e)) - 1e-12)
            n_t3 += 1

    # Theorem 4.1: Exact Volterra-KL Lyapunov dissipation identity & global exponential decay
    rng4 = np.random.default_rng(202633)
    max_vdot_err = 0.0
    max_vexp_viol = 0.0
    n_t4 = 0

    for n in [3, 5, 7]:
        for _ in range(20):
            B_raw = rng4.exponential(1.0, size=(n, n)) + 0.05
            gamma = rng4.uniform(0.5, 2.0, size=n)
            K0 = next_gen_matrix(B_raw, gamma)
            r0_raw, _, _ = perron_eigenpair(K0)
            B = B_raw * (rng4.uniform(1.5, 3.5) / r0_raw)
            K = next_gen_matrix(B, gamma)
            x_star, _ = solve_endemic(K)
            P_star, pi_star = endemic_markov(K, x_star)

            x0 = rng4.uniform(0.05, 0.95, size=n)
            # Instantaneous dV/dt check
            grad_v = (pi_star / (gamma * x_star)) * (1.0 - x_star / x0)
            vdot_num = float(np.dot(grad_v, sis_rhs(B, gamma, x0)))
            mix, sat = volterra_kl_dissipation(x0, x_star, P_star, pi_star)
            max_vdot_err = max(max_vdot_err, abs(vdot_num - (-(mix + sat))))

            # Global exponential decay check along trajectory
            c0 = min(1.0, float(np.min(x0 / x_star)))
            rate = c0 * float(np.min(B @ x_star))
            traj = rk4_sis(B, gamma, x0, dt=0.005, steps=400)
            V0 = volterra_kl(traj[0], x_star, pi_star, gamma)
            Vend = volterra_kl(traj[-1], x_star, pi_star, gamma)
            max_vexp_viol = max(max_vexp_viol, Vend - V0 * exp(-rate * 2.0) - 1e-11)
            n_t4 += 1

    # Theorem 5.1: Green-Kubo exact Hessian of log R0(u) & convex KKT optimal control
    rng5 = np.random.default_rng(202634)
    max_grad_err = 0.0
    max_hess_err = 0.0
    min_hess_eig = 1e9
    max_lb_viol = 0.0
    n_t5 = 0
    bench_rows = []

    for idx_n, n in enumerate([3, 4, 5, 6]):
        for trial in range(15):
            B_raw = rng5.exponential(1.0, size=(n, n)) + 0.05
            gamma = rng5.uniform(0.5, 2.0, size=n)
            K = next_gen_matrix(B_raw, gamma)
            r0, p, H = green_kubo_hessian_log_r0(K)
            min_hess_eig = min(min_hess_eig, float(np.min(np.linalg.eigvalsh(H))))

            h = rng5.normal(scale=0.5, size=n)
            eps = 1e-5
            rp, _, _ = perron_eigenpair(np.exp(-eps * h)[:, None] * K)
            rm, _, _ = perron_eigenpair(np.exp(eps * h)[:, None] * K)
            d1_num = (log(rp) - log(rm)) / (2.0 * eps)
            d2_num = (log(rp) - 2.0 * log(r0) + log(rm)) / (eps ** 2)
            d1_ana = -float(np.dot(p, h))
            d2_ana = float(h @ H @ h)
            max_grad_err = max(max_grad_err, abs(d1_num - d1_ana))
            max_hess_err = max(max_hess_err, abs(d2_num - d2_ana))

            # Convex lower bound log R0(u) >= log R0(0) - <p(0), u>
            u = rng5.uniform(0.0, 1.0, size=n)
            ru, _, _ = perron_eigenpair(np.exp(-u)[:, None] * K)
            max_lb_viol = max(max_lb_viol, (log(r0) - float(np.dot(p, u))) - log(ru) - 1e-12)

            if trial == 0:
                B_sc = B_raw * (2.5 / r0)
                K_sc = next_gen_matrix(B_sc, gamma)
                xs, it_e = solve_endemic(K_sc)
                Ps, pis = endemic_markov(K_sc, xs)
                Js = sis_jacobian(B_sc, gamma, xs)
                r0s, ps, Hs = green_kubo_hessian_log_r0(K_sc)
                bench_rows.append({
                    "case": f"Net_n{n}",
                    "R0": r0s,
                    "x_min": float(np.min(xs)),
                    "x_max": float(np.max(xs)),
                    "alpha_J": float(np.max(np.linalg.eigvals(Js).real)),
                    "hazard_floor": -float(np.min(B_sc @ xs)),
                    "max_p": float(np.max(ps)),
                    "gk_trace": float(np.trace(Hs)),
                })
            n_t5 += 1

    res = {
        "theorem_2_1": {
            "n_checks": n_t2,
            "max_sub_viol": max_sub_viol,
            "max_env_viol": max_env_viol,
            "max_thomp_nl_viol": max_thomp_nl_viol,
            "max_thomp_lin_viol": max_thomp_lin_viol,
        },
        "theorem_3_1": {
            "n_checks": n_t3,
            "max_fac_err": max_fac_err,
            "max_absc_viol": max_absc_viol,
            "max_sens_err": max_sens_err,
            "max_cons_err": max_cons_err,
            "max_elast_viol": max_elast_viol,
        },
        "theorem_4_1": {
            "n_checks": n_t4,
            "max_vdot_err": max_vdot_err,
            "max_vexp_viol": max_vexp_viol,
        },
        "theorem_5_1": {
            "n_checks": n_t5,
            "max_grad_err": max_grad_err,
            "max_hess_err": max_hess_err,
            "min_hess_eig": min_hess_eig,
            "max_lb_viol": max_lb_viol,
            "bench_rows": bench_rows,
        },
    }
    out = ROOT / "verification_results.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    verify_all()
