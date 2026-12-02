from stat_tools import compute_error, compute_block_count, jackknife
import numpy as np

def fit_correlation_length(chi, r, weights):
    fit = np.polyfit(r, np.log(np.sqrt(r)*chi[r]), deg=1, w=weights)
    
    return -1/fit[0]

def measure_lattice(lattice, T, sample_count, thermalization_count, compute_correlation=False):
    T_points = len(T)

    m_abs = np.zeros(T_points)
    m_abs_err = np.zeros(T_points)

    m_squared = np.zeros(T_points)
    m_squared_err = np.zeros(T_points)

    m_4th = np.zeros(T_points)
    m_4th_err = np.zeros(T_points)

    energy = np.zeros(T_points)
    energy_err = np.zeros(T_points)

    energy_squared = np.zeros(T_points)
    energy_squared_err = np.zeros(T_points)

    corr_len = np.zeros(T_points)
    corr_len_err = np.zeros(T_points)

    for i in range(T_points):
        lattice.T = T[i]

        # do thermalization after changing temperature
        for _ in range(thermalization_count):
            lattice.update()

        m_samples = []
        energy_samples = []
        correlations = []

        # keep looping until there are enough samples
        more_samples = True
        count = 0
        while more_samples:
            count += 1
            print(f'measuring T={T[i]}, pass {count}')

            for _ in range(sample_count):
                lattice.update()

                m_samples.append(lattice.average_magnetization())
                energy_samples.append(lattice.average_site_energy())

                if compute_correlation:
                    correlations.append([lattice.correlation_function(r) for r in range(lattice.width // 2 + 1)])
                    
            # compute <|m|> and error
            m_abs_samples = np.abs(m_samples)
            m_abs[i] = np.mean(m_abs_samples)
            try:
                m_abs_err[i] = compute_error(m_abs_samples)
            except RuntimeError as e:
                print(e, 'T = ', T[i])

            # compute <m^2> and error
            m_squared_samples = np.power(m_samples, 2)
            m_squared[i] = np.mean(m_squared_samples)
            try:
                m_squared_err[i] = compute_error(m_squared_samples)
            except RuntimeError as e:
                print(e, 'T = ', T[i])

            # compute <m^4> and error
            m_4th_samples = np.power(m_samples, 4)
            m_4th[i] = np.mean(m_4th_samples)
            try:
                m_4th_err[i] = compute_error(m_4th_samples)
            except RuntimeError as e:
                print(e, 'T = ', T[i])

            # compute <e> and error
            energy[i] = np.mean(energy_samples)
            try:
                energy_err[i] = compute_error(energy_samples)
            except RuntimeError as e:
                print(e, 'T = ', T[i])
            
            # compute <e^2> and error
            energy_squared_samples = np.power(energy_samples, 2)
            energy_squared[i] = np.mean(energy_squared_samples)
            try:
                energy_squared_err[i] = compute_error(energy_squared_samples)
            except RuntimeError as e:
                print(e, 'T = ', T[i])

            n_blocks, more_samples = compute_block_count(energy_samples, energy_squared_samples, m_samples, m_squared_samples)

        # compute correlation length
        if compute_correlation:
            chi_samples = np.array(correlations-m_abs[i]**2)
            chi = np.mean(chi_samples, axis=0)

            # if a point is negative, anything after is garbage
            bad = chi <= 0
            bad_i = np.argmax(bad) if np.any(bad) else len(chi)

            # fitting < 3 points is useless
            if bad_i - 1 < 3:
                corr_len[i] = corr_len_err[i] = np.nan
                continue

            chi = chi[1:bad_i]

            chi_err = np.zeros(bad_i-1)
            for j in range(bad_i-1):
                try:
                    chi_err[j] = compute_error(chi_samples[:, j+1])
                except RuntimeError as e:
                    print(e, 'T = ', T[i]) 

            # if compute error fails disregard the point
            if np.any(chi_err == 0):
                corr_len[i] = corr_len_err[i] = np.nan
                continue

            r = range(1, len(chi)+1)
            Y = np.log(np.sqrt(r)*chi)
            weights = chi_err/chi

            corr_len[i], corr_len_err[i] = jackknife(
                lambda c, m: fit_correlation_length(np.mean(c, axis=0) - np.mean(np.abs(m))**2, r, weights),
                correlations, m_samples, n_blocks=n_blocks
            )

    results = {
        'm_abs': m_abs,
        'm_abs_err': m_abs_err,
        'm2': m_squared,
        'm2_err': m_squared_err,
        'm4': m_4th,
        'm4_err': m_4th_err,

        'energy': energy,
        'energy_err': energy_err,
        'energy2': energy_squared,
        'energy2_err': energy_squared_err
    }

    if compute_correlation:
        results['corr_len'] = corr_len
        results['corr_len_err'] = corr_len_err

    return results

def find_intersection_T(curve1, curve2, T):
    i = np.where(np.diff(np.sign(curve1-curve2)) != 0)[0][0]

    return T[i] + (T[i+1]-T[i])*(curve2[i]-curve1[i])/((curve1[i+1]-curve1[i])-(curve2[i+1]-curve2[i]))