"""Core mathematical library for Multigroup SIS Epidemic Networks (Track S, ARR-2026-352ESGYHXQ9Y0VDJ)."""

from __future__ import annotations

from math import exp, log
import numpy as np


def thompson_distance(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.max(np.abs(np.log(x) - np.log(y))))


def next_gen_matrix(B: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    return B / gamma[:, None]


def perron_eigenpair(K: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (R0, v_left, w_right) with v_left, w_right > 0, <v, w> = 1, max(w) = 1."""
    eigvals, eigvecs = np.linalg.eig(K)
    idx = int(np.argmax(eigvals.real))
    r0 = float(eigvals[idx].real)
    w = eigvecs[:, idx].real
    if np.sum(w) < 0:
        w = -w
    w = np.abs(w)
    w = w / np.max(w)

    eigvals_l, eigvecs_l = np.linalg.eig(K.T)
    idx_l = int(np.argmax(eigvals_l.real))
    v = eigvecs_l[:, idx_l].real
    if np.sum(v) < 0:
        v = -v
    v = np.abs(v)
    v = v / float(np.dot(v, w))
    return r0, v, w


def sis_map(K: np.ndarray, x: np.ndarray) -> np.ndarray:
    kx = K @ x
    return kx / (1.0 + kx)


def solve_endemic(K: np.ndarray, tol: float = 1e-14, max_iter: int = 20000) -> tuple[np.ndarray, int]:
    """Compute unique endemic equilibrium x* in (0,1)^n for R0 > 1 via fixed-point map T."""
    n = K.shape[0]
    x = np.full(n, 0.5, dtype=float)
    for it in range(1, max_iter + 1):
        xn = sis_map(K, x)
        if np.max(np.abs(xn - x)) < tol:
            return xn, it
        x = xn
    return x, max_iter


def sis_rhs(B: np.ndarray, gamma: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (1.0 - x) * (B @ x) - gamma * x


def endemic_markov(K: np.ndarray, x_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return row-stochastic endemic Markov matrix P* and its stationary distribution pi*."""
    P = ((1.0 - x_star) / x_star)[:, None] * K * x_star[None, :]
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi = np.abs(eigvecs[:, idx].real)
    pi = pi / np.sum(pi)
    return P, pi


def sis_jacobian(B: np.ndarray, gamma: np.ndarray, x_star: np.ndarray) -> np.ndarray:
    return (1.0 - x_star)[:, None] * B - np.diag(B @ x_star + gamma)


def volterra_kl(x: np.ndarray, x_star: np.ndarray, pi_star: np.ndarray, gamma: np.ndarray) -> float:
    z = x / x_star
    return float(np.sum((pi_star / gamma) * (z - 1.0 - np.log(z))))


def volterra_kl_dissipation(
    x: np.ndarray, x_star: np.ndarray, P_star: np.ndarray, pi_star: np.ndarray
) -> tuple[float, float]:
    """Return exact (mixing_diss, saturation_diss) >= 0 so dV/dt = -(mixing_diss + saturation_diss)."""
    z = x / x_star
    ratio = z[None, :] / z[:, None]
    phi = ratio - 1.0 - np.log(ratio)
    mix = float(np.sum((pi_star[:, None] * P_star) * phi))
    pz = P_star @ z
    sat = float(np.sum(pi_star * (x_star / (1.0 - x_star)) * (((z - 1.0) ** 2) / z) * pz))
    return mix, sat


def green_kubo_hessian_log_r0(K: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (R0, p_perron, H_log_R0) where H_log_R0 = D_p (2 Z - I + 1 p^T) (symmetrized)."""
    r0, v, w = perron_eigenpair(K)
    p = v * w
    Q = (1.0 / r0) * (1.0 / w)[:, None] * K * w[None, :]
    n = K.shape[0]
    ones_p = np.outer(np.ones(n), p)
    Z = np.linalg.inv(np.eye(n) - Q + ones_p) - ones_p
    Dp = np.diag(p)
    M = Dp @ (2.0 * Z - np.eye(n) + ones_p)
    H = 0.5 * (M + M.T)
    return r0, p, H


def rk4_sis(B: np.ndarray, gamma: np.ndarray, x0: np.ndarray, dt: float, steps: int) -> np.ndarray:
    traj = np.zeros((steps + 1, len(x0)), dtype=float)
    traj[0] = x0
    x = x0.copy()
    for k in range(steps):
        k1 = sis_rhs(B, gamma, x)
        k2 = sis_rhs(B, gamma, x + 0.5 * dt * k1)
        k3 = sis_rhs(B, gamma, x + 0.5 * dt * k2)
        k4 = sis_rhs(B, gamma, x + dt * k3)
        x = np.clip(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 1e-15, 1.0)
        traj[k + 1] = x
    return traj
