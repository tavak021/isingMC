import numpy as np

rng = np.random.default_rng()


def seed(n):
    global rng
    rng = np.random.default_rng(n)


def neighbors(L, d):
    sites = np.arange(L**d).reshape((L,) * d)
    columns = []
    for axis in range(d):
        for shift in (1, -1):
            columns.append(np.roll(sites, shift, axis=axis).ravel())
    return np.stack(columns, axis=1)



def checkerboard(L, d):
    if L % 2:
        raise ValueError("checkerboard Metropolis needs an even L")
    return (np.indices((L,) * d).sum(axis=0) % 2 == 0).ravel()


def energy(s, nbr):
    return -int(np.sum(s * s[nbr[:, ::2]].sum(axis=1)))


def metropolis_sweep(s, nbr, beta, mask):
    for m in (mask, ~mask):
        dE = 2 * s * s[nbr].sum(axis=1)
        flip = m & (rng.random(s.size) < np.exp(-beta * dE))
        s[flip] *= -1


def wolff_step(s, nbr, beta):
    p = 1.0 - np.exp(-2.0 * beta)
    start = rng.integers(s.size)
    spin = s[start]
    s[start] = -spin
    shell = np.array([start])
    size = 1
    while shell.size:
        candidates = nbr[shell].ravel()
        aligned = candidates[s[candidates] == spin]
        # Test each bond before merging repeated sites.
        shell = np.unique(aligned[rng.random(aligned.size) < p])
        s[shell] = -spin
        size += shell.size
    return size


def run(s, nbr, beta, n_sweeps, n_clusters=0, mask=None):
    N = s.size
    e, m = np.empty(n_sweeps), np.empty(n_sweeps)
    flipped = 0
    for t in range(n_sweeps):
        if n_clusters > 0:
            for _ in range(n_clusters):
                flipped += wolff_step(s, nbr, beta)
        else:
            metropolis_sweep(s, nbr, beta, mask)
        e[t] = energy(s, nbr) / N
        m[t] = s.mean()
    return e, m, flipped / max(n_sweeps * n_clusters, 1)


def simulate(L, d, T, n_sweeps, n_therm=None, wolff=True, s=None, rng_seed=None):
    if rng_seed is not None:
        seed(rng_seed)
    nbr, beta = neighbors(L, d), 1.0 / T
    if s is None:
        s = np.ones(L**d, dtype=np.int8)
    if n_therm is None:
        n_therm = max(n_sweeps // 10, 100)

    mask = None
    n_clusters = 0
    if wolff:
        # Tune during warmup, then keep the cluster count fixed for sampling.
        n_clusters = 1
        for _ in range(3):
            _, _, mean_size = run(s, nbr, beta, max(n_therm // 3, 1), n_clusters)
            n_clusters = max(1, round(s.size / mean_size))
    else:
        mask = checkerboard(L, d)
        run(s, nbr, beta, n_therm, mask=mask)

    e, m, _ = run(s, nbr, beta, n_sweeps, n_clusters, mask)
    return e, m, s
