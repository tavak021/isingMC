import numpy as np


def compute_autocorrelation(centered_values, t, variance=None):
    if t == 0:
        return 1
    if variance is None:
        variance = np.mean(centered_values**2)
    return np.mean(centered_values[:-t] * centered_values[t:]) / variance


def compute_integration_time(samples):
    centered = samples - np.mean(samples)
    variance = np.mean(centered**2)
    if variance == 0:
        raise RuntimeError("Series is constant")

    tau = 0.5
    for t in range(1, len(samples) // 2):
        tau += compute_autocorrelation(centered, t, variance)
        if t > 8 * tau:
            return tau
    raise RuntimeError("Not enough samples to compute integration time")


def compute_error(samples):
    tau = tau_int_auto(samples) # originally used compute_integration_time
    effective_samples = len(samples) / (2 * tau)
    return np.std(samples) / np.sqrt(effective_samples)


def cluster_near_Tc(center, width, amount, num_points):
    grid = np.linspace(-1, 1, num_points)
    return center + width * (np.sinh(amount * grid) / (2 * np.sinh(amount)))


def tau_int_auto(values, c=8.0):
    centered = np.asarray(values, float) - np.mean(values)
    n = len(centered)
    spectrum = np.fft.rfft(centered, 2 * n)
    acf = np.fft.irfft(spectrum * spectrum.conj())[:n]
    if acf[0] == 0:
        return 0.5

    tau = 0.5 + np.cumsum(acf[1:] / acf[0])
    for lag, estimate in enumerate(tau, start=1):
        if lag >= c * estimate:
            return estimate
    return tau[-1]


def jackknife(f, *series, n_blocks=20):
    n = len(series[0]) // n_blocks * n_blocks
    samples = [np.asarray(x)[:n] for x in series]
    estimate = np.asarray(f(*samples))
    replicates = []
    for block in np.arange(n).reshape(n_blocks, -1):
        remaining = [np.delete(x, block, axis=0) for x in samples]
        replicates.append(f(*remaining))
    replicates = np.asarray(replicates)
    variance = np.mean((replicates - replicates.mean(axis=0))**2, axis=0)
    return estimate, np.sqrt((n_blocks - 1) * variance)


# figure out how many blocks to use with the jackknife
# the idea is if a quantity depends on multiple simple quantities (<m^2>-<m>^2 for example), 
# the block size should be much larger than the longest integrated autocorrelation time
def compute_block_count(*samples, min_blocks=10, max_blocks=50, multiple_tau=10):
    tau = 0.5
    for sample in samples:
        try:
            tau = max(tau, compute_integration_time(np.asarray(sample)))
        except RuntimeError:
            pass

    n_blocks = int(len(samples[0]) // (multiple_tau * tau))
    more_samples = n_blocks < min_blocks

    return (max(min_blocks, min(max_blocks, n_blocks)), more_samples)