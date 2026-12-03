import numpy as np

# p(t) = (<A_i A_(i+t)> - <A>^2)/(<A^2>-<A>^2)
# takes already centered values to kill the <A>
def compute_autocorrelation(centered_values, t, variance):
    if t == 0: return 1

    shifted_product = centered_values * np.roll(centered_values, -t)
    time_correlation = np.mean(shifted_product[:-t])

    return time_correlation/variance

# the effective number of samples n_eff = n/(2*tau_int)
def compute_integration_time(samples):
    centered_values = samples-np.mean(samples)
    variance = np.mean(centered_values**2)

    if variance == 0: raise RuntimeError("Series is constant")

    # keep adding new points until number of samples much larger than rolling integration time
    integration_time = 0.5
    for t in range(1, int(len(samples)/2)):
        integration_time += compute_autocorrelation(centered_values, t, variance)
        if t > 8*integration_time:
            return integration_time

    raise RuntimeError('Not enough samples to compute integration time')

def compute_error(samples):
    integration_time = compute_integration_time(np.array(samples))
    effective_samples = len(samples)/(2*integration_time)
    error = np.std(samples)/np.sqrt(effective_samples)

    return error

def cluster_near_Tc(center, width, amount, num_points):
    sinh = np.sinh(amount*np.linspace(-1, 1, num=num_points))/(2*np.sinh(amount))
    return width*sinh + center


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
def compute_block_count(*samples, min_blocks=10, max_blocks=50, multiple_tau=20):
    tau = 0.5
    for sample in samples:
        try:
            tau = max(tau, compute_integration_time(np.asarray(sample)))
        except RuntimeError:
            pass

    n_blocks = int(len(samples[0]) // (multiple_tau * tau))
    more_samples = n_blocks < min_blocks

    return (max(min_blocks, min(max_blocks, n_blocks)), more_samples)
