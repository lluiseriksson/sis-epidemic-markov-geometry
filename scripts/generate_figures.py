"""Generate 2 publication-grade compact vector PDF figures for Track S (ARR-2026-352ESGYHXQ9Y0VDJ)."""

from __future__ import annotations

import pathlib
import sys
from math import exp, log

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sis_network import (
    endemic_markov,
    green_kubo_hessian_log_r0,
    next_gen_matrix,
    perron_eigenpair,
    rk4_sis,
    sis_map,
    solve_endemic,
    thompson_distance,
    volterra_kl,
)

FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Nonlinear Thompson contraction of endemic map T(x) on [x^-, x^+] (n=6, seed 202631)
    rng = np.random.default_rng(202631)
    n = 6
    B_raw = rng.exponential(1.0, size=(n, n)) + 0.05
    gamma = rng.uniform(0.5, 2.0, size=n)
    K0 = next_gen_matrix(B_raw, gamma)
    r0_raw, _, _ = perron_eigenpair(K0)
    B = B_raw * (2.5 / r0_raw)
    K = next_gen_matrix(B, gamma)
    r0, _, w = perron_eigenpair(K)
    x_star, _ = solve_endemic(K)
    x_lo = (1.0 - 1.0 / r0) * w
    alpha = float(np.min(x_lo))

    x = x_lo.copy()
    ds = [thompson_distance(x, x_star)]
    nl_env = [ds[0]]
    lin_env = [ds[0]]
    for _ in range(18):
        x = sis_map(K, x)
        ds.append(thompson_distance(x, x_star))
        d_prev = nl_env[-1]
        nl_env.append(log(exp(d_prev) / (1.0 - alpha + alpha * exp(d_prev))))
        lin_env.append((1.0 - alpha) * lin_env[-1])
    ks = np.arange(len(ds))
    ax1.semilogy(ks, ds, "bo-", lw=1.9, ms=4.2, label=r"Actual $d_T(T^k(x_0), x^*)$")
    ax1.semilogy(ks, nl_env, "g--", lw=1.7, label=rf"Nonlinear bound (Thm. 2.1, $\alpha={alpha:.3f}$)")
    ax1.semilogy(ks, lin_env, "r:", lw=1.7, label=rf"Linear bound $(1-\alpha)^k d_0$")
    ax1.set_xlabel(r"Fixed-point iteration $k$")
    ax1.set_ylabel(r"Thompson distance $d_T(x_k, x^*)$")
    ax1.set_title(r"(a) Sharp Thompson Contraction ($n=6, R_0=2.5$)")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): Global Volterra-KL Lyapunov exponential decay of nonlinear SIS ODE
    P_star, pi_star = endemic_markov(K, x_star)
    x0 = np.array([0.12, 0.85, 0.20, 0.90, 0.15, 0.78])
    c0 = min(1.0, float(np.min(x0 / x_star)))
    rate = c0 * float(np.min(B @ x_star))
    dt = 0.01
    steps = 400
    traj = rk4_sis(B, gamma, x0, dt=dt, steps=steps)
    ts = np.arange(steps + 1) * dt
    vs = np.array([max(volterra_kl(traj[k], x_star, pi_star, gamma), 1e-16) for k in range(steps + 1)])
    ax2.semilogy(ts, vs, "b-", lw=1.9, label=r"Volterra–KL Lyapunov $V(x(t))$")
    ax2.semilogy(ts, vs[0] * np.exp(-rate * ts), "r--", lw=1.7,
                 label=rf"Global envelope $V(x_0)e^{{-c_0 \min(Bx^*) t}}$ (rate={rate:.3f})")
    ax2.set_xlabel(r"Time $t$")
    ax2.set_ylabel(r"Volterra–KL functional $V(x(t))$")
    ax2.set_title(r"(b) Global Exponential Contraction (Theorem 4.1)")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig1_thompson_and_volterra.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Spectral abscissa alpha(J(x*)) bracketed by [-max(Bx*), -min(Bx*)] across R0 in [1.1, 4.0]
    rng = np.random.default_rng(202632)
    n = 6
    B_raw = rng.exponential(1.0, size=(n, n)) + 0.05
    gamma = rng.uniform(0.5, 2.0, size=n)
    r0_raw, _, _ = perron_eigenpair(next_gen_matrix(B_raw, gamma))
    r0s = np.linspace(1.1, 4.0, 35)
    abscs, lo_b, hi_b = [], [], []
    for r0_t in r0s:
        B = B_raw * (r0_t / r0_raw)
        K = next_gen_matrix(B, gamma)
        xs, _ = solve_endemic(K)
        J = (1.0 - xs)[:, None] * B - np.diag(B @ xs + gamma)
        abscs.append(float(np.max(np.linalg.eigvals(J).real)))
        bx = B @ xs
        lo_b.append(-float(np.max(bx)))
        hi_b.append(-float(np.min(bx)))
    ax1.fill_between(r0s, lo_b, hi_b, color="#93c5fd", alpha=0.35, label=r"Theorem 3.1 bracket $[-\max(Bx^*), -\min(Bx^*)]$")
    ax1.plot(r0s, abscs, "b-", lw=2.0, label=r"Exact spectral abscissa $\alpha(J(x^*))$")
    ax1.plot(r0s, hi_b, "r--", lw=1.5, label=r"Upper hazard floor $-\min_i (Bx^*)_i$")
    ax1.set_xlabel(r"Basic reproduction number $R_0$")
    ax1.set_ylabel(r"Spectral abscissa $\alpha(J(x^*))$")
    ax1.set_title(r"(a) Endemic Spectral-Abscissa Bracket (Theorem 3.1)")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): Convex log R0(u) reduction: Equalized Perron-Centrality Optimal Control vs Uniform Control
    rng2 = np.random.default_rng(202634)
    n2 = 5
    # Heterogeneous hub-spoke + random network so targeting matters strongly
    B2 = rng2.exponential(0.25, size=(n2, n2)) + 0.05
    B2[0, :] += 1.6
    B2[:, 0] += 1.6
    g2 = np.array([0.8, 1.0, 1.1, 0.9, 1.2])
    K2 = next_gen_matrix(B2, g2)
    r0_0, p0, _ = green_kubo_hessian_log_r0(K2)
    budgets = np.linspace(0.0, 3.0, 30)
    r0_unif = []
    r0_opt = []
    r0_lb = []
    for B_bud in budgets:
        # Uniform u_i = B_bud / n2
        u_u = np.full(n2, B_bud / n2)
        ru, _, _ = perron_eigenpair(np.exp(-u_u)[:, None] * K2)
        r0_unif.append(ru)
        # Projected gradient descent on convex f(u) = log R0(u) over simplex {u >= 0, sum u = B_bud}
        u = u_u.copy()
        if B_bud > 0:
            for step in range(250):
                _, p_cur, _ = green_kubo_hessian_log_r0(np.exp(-u)[:, None] * K2)
                u = u + 0.4 * p_cur
                # Project onto {u >= 0, sum u = B_bud}
                v_s = np.sort(u)[::-1]
                cssv = np.cumsum(v_s) - B_bud
                ind = np.arange(1, n2 + 1)
                cond = v_s - cssv / ind > 0
                rho_idx = ind[cond][-1]
                theta = cssv[cond][-1] / float(rho_idx)
                u = np.maximum(u - theta, 0.0)
        ro, _, _ = perron_eigenpair(np.exp(-u)[:, None] * K2)
        r0_opt.append(ro)
        r0_lb.append(r0_0 * exp(-float(np.max(p0)) * B_bud))
    ax2.plot(budgets, r0_unif, "b--", lw=1.8, label=r"Uniform recovery increase ($u_i = B/n$)")
    ax2.plot(budgets, r0_opt, "g-", lw=2.0, label=r"Perron-centrality optimal control $u^*$")
    ax2.plot(budgets, r0_lb, "r:", lw=1.6, label=r"Theorem 5.1 floor $R_0(0)\exp(-\max_i p_i(0)\,B)$")
    ax2.axhline(1.0, color="k", ls="-.", lw=1.0, alpha=0.65, label=r"Epidemic threshold $R_0 = 1$")
    ax2.set_xlabel(r"Total log-recovery budget $B = \sum_i u_i$")
    ax2.set_ylabel(r"Controlled reproduction number $R_0(u)$")
    ax2.set_title(r"(b) Convex Perron-Centrality Control (Theorem 5.1)")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig2_abscissa_and_control.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated both Track S vector figures in", FIG_DIR)
