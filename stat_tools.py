import numpy as np

# p(t) = (<A_i A_(i+t)> - <A>^2)/(<A^2>-<A>^2)
# this also subtracts the mean to kill terms
def compute_autocorrelation(centered_values, t):
    if t == 0: return 1

    shifted_product = centered_values * np.roll(centered_values, -t)
    time_correlation = np.mean(shifted_product[:-t])

    return time_correlation/(np.mean(centered_values**2))

# the effective number of samples n_eff = n/(2*tau_int)
def compute_tau_int(values, window=500):
    centered_values = values-np.mean(values)
    tau_int = 0.5

    for t in range(1, window):
        tau_int += compute_autocorrelation(centered_values, t)

    return tau_int

def cluster_near_Tc(center, width, amount, num_points):
    sinh = np.sinh(amount*np.linspace(-1, 1, num=num_points))/(2*np.sinh(amount))
    return width*sinh + center

    