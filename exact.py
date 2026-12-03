import numpy as np


def _bond_sums(states, L, d):
    bits = (states[:, None] >> np.arange(L**d)) & 1
    spins = (1 - 2 * bits).astype(np.int8).reshape((-1,) + (L,) * d)
    axes = tuple(range(1, d + 1))
    bonds = np.zeros(len(states), dtype=np.int64)
    for axis in axes:
        bonds += np.sum(spins * np.roll(spins, 1, axis=axis), axis=axes)
    return bonds


def density_of_states(L, d, chunk=1 << 20):
    N = L**d
    if N > 30:
        raise ValueError(f"2^{N} configurations is too many to enumerate")

    nbonds = d * N
    g = np.zeros(2 * nbonds + 1, dtype=np.int64)

    # Fix one spin and recover the other half by reversing all spins (same bond sum).
    total = 1 << (N - 1)
    for start in range(0, total, chunk):
        states = np.arange(start, min(start + chunk, total), dtype=np.int64) << 1
        np.add.at(g, _bond_sums(states, L, d) + nbonds, 1)

    g *= 2
    S_values = np.arange(-nbonds, nbonds + 1)
    keep = g > 0
    return S_values[keep], g[keep]


ONSAGER_TC = 2.0 / np.log(1.0 + np.sqrt(2.0))   # 2D infinite lattice, J = 1
