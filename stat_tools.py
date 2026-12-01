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

    