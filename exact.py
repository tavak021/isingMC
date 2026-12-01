import numpy as np


def _configuration_sums(states, L, d):
    bits = (states[:, None] >> np.arange(L**d)) & 1
    spins = (1 - 2 * bits).astype(np.int8).reshape((-1,) + (L,) * d)
    axes = tuple(range(1, d + 1))
    bonds = np.zeros(len(states), dtype=np.int64)
    for axis in axes:
        bonds += np.sum(spins * np.roll(spins, 1, axis=axis), axis=axes)
    return bonds, spins.sum(axis=axes)


def density_of_states(L, d, chunk=1 << 20):
    N = L**d
    if N > 30:
        raise ValueError(f"2^{N} configurations is too many to enumerate")

    nbonds = d * N
    g = np.zeros((2 * nbonds + 1, 2 * N + 1), dtype=np.int64)

    # Fix one spin and recover the other half by reversing all spins.
    total = 1 << (N - 1)
    for start in range(0, total, chunk):
        states = np.arange(start, min(start + chunk, total), dtype=np.int64) << 1
        S, M = _configuration_sums(states, L, d)
        np.add.at(g, (S + nbonds, M + N), 1)

    g += g[:, ::-1]
    S_values = np.arange(-nbonds, nbonds + 1)
    M_values = np.arange(-N, N + 1)
    keep_S = g.any(axis=1)
    return S_values[keep_S], M_values, g[keep_S]


def thermodynamics(dos, N, T, J=1.0, B=0.0):
    S_values, M_values, g = dos
    T = np.atleast_1d(np.asarray(T, dtype=float))
    beta = 1.0 / T

    rows, cols = np.nonzero(g)
    M = M_values[cols]
    E = -J * S_values[rows] - B * M
    m = M / N

    log_weights = np.log(g[rows, cols]) - beta[:, None] * E
    offset = log_weights.max(axis=1)
    weights = np.exp(log_weights - offset[:, None])
    total = weights.sum(axis=1)
    p = weights / total[:, None]
    lnZ = np.log(total) + offset

    E1 = p @ E
    E2 = p @ (E**2)
    ma = p @ np.abs(m)
    m2 = p @ (m**2)
    m4 = p @ (m**4)
    out = dict(
        T=T,
        lnZ=lnZ,
        e=E1 / N,
        c=beta**2 * (E2 - E1**2) / N,
        m_abs=ma,
        m2=m2,
        m4=m4,
        chi=beta * N * (m2 - ma**2),
        U4=1 - m4 / (3 * m2**2),
        f=-T * lnZ / N,
    )
    out["s"] = (out["e"] - out["f"]) / T
    return out


def exact_ising(L, d, T, J=1.0, B=0.0):
    return thermodynamics(density_of_states(L, d), L**d, T, J, B)


def config_probabilities(L, d, T, J=1.0, B=0.0):
    """Configuration indices encode down spins as set bits."""
    states = np.arange(1 << (L**d), dtype=np.int64)
    S, M = _configuration_sums(states, L, d)
    E = -J * S - B * M
    w = np.exp(-(E - E.min()) / T)
    return w / w.sum()


def transfer_matrix_1d(N, T, J=1.0, B=0.0):
    """Exact ln Z for a periodic 1D chain of N spins: Z = lambda_+^N + lambda_-^N."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    b = 1.0 / T
    root = np.sqrt(np.exp(2 * b * J) * np.sinh(b * B) ** 2 + np.exp(-2 * b * J))
    lp = np.exp(b * J) * np.cosh(b * B) + root
    lm = np.exp(b * J) * np.cosh(b * B) - root
    return N * np.log(lp) + np.log1p((lm / lp) ** N)


ONSAGER_TC = 2.0 / np.log(1.0 + np.sqrt(2.0))   # 2D infinite lattice, J = 1


def onsager_m(T):
    """Spontaneous magnetization of the infinite 2D lattice (J = 1)."""
    T = np.asarray(T, dtype=float)
    out = np.zeros_like(T)
    below = T < ONSAGER_TC
    out[below] = (1 - np.sinh(2 / T[below]) ** -4) ** 0.125
    return out
