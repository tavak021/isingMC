from stat_tools import compute_error, compute_block_count, jackknife
import numpy as np

def fit_correlation_length(chi, r, weights):
    fit = np.polyfit(r, np.log(np.sqrt(r)*chi[r]), deg=1, w=weights)
    
    return -1/fit[0]

def measure_lattice(lattice, T, sample_count, thermalization_count, binder_only=False):
    T_points = len(T)
    N = lattice.width ** lattice.dimension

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

    if not binder_only:
        corr_len = np.zeros(T_points)
        corr_len_err = np.zeros(T_points)

        heat_cap = np.zeros(T_points)
        heat_cap_err = np.zeros(T_points)

        susceptibility = np.zeros(T_points)
        susceptibility_err = np.zeros(T_points)

    else:
        binder = np.zeros(T_points)
        binder_err = np.zeros(T_points)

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

                if not binder_only:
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

        if not binder_only:
            # compute heat capacity
            heat_cap[i], heat_cap_err[i] = jackknife(
                lambda energy2, energy: N*(np.mean(energy2) - np.mean(energy)**2)/T[i]**2,
                energy_squared_samples, energy_samples, n_blocks=n_blocks
            )

            # compute susceptibility
            susceptibility[i], susceptibility_err[i] = jackknife(
                lambda m2, m: N*(np.mean(m2) - np.mean(m)**2)/T[i],
                m_squared_samples, m_samples, n_blocks=n_blocks
            )

            # compute correlation length
            chi, chi_err = jackknife(
                lambda corr, m: np.mean(corr, axis=0) - np.mean(np.abs(m))**2,
                correlations, m_samples, n_blocks=n_blocks
            )

            # if a point is within 3 sigma of zero, everything after is garbage
            bad = chi <= 3*chi_err
            bad_i = np.argmax(bad) if np.any(bad) else len(chi)

            if bad_i - 1 < 3 or np.any(chi_err[1:bad_i] == 0):
                corr_len[i] = corr_len_err[i] = np.nan
                continue

            r = np.arange(1, bad_i)
            weights = chi[r]/chi_err[r]

            corr_len[i], corr_len_err[i] = jackknife(
                lambda corr, m: fit_correlation_length(np.mean(corr, axis=0) - np.mean(np.abs(m))**2, r, weights),
                correlations, m_samples, n_blocks=n_blocks
            )
        else:
            binder[i], binder_err[i] = jackknife(
                lambda m4, m2: 1 - np.mean(m4)/(3*np.mean(m2)**2),
                m_4th_samples, m_squared_samples, n_blocks=n_blocks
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

    if not binder_only:
        results['corr_len'] = corr_len
        results['corr_len_err'] = corr_len_err

        results['heat_cap'] = heat_cap
        results['heat_cap_err'] = heat_cap_err

        results['susceptibility'] = susceptibility
        results['susceptibility_err'] = susceptibility_err
    else:
        results['binder'] = binder
        results['binder_err'] = binder_err

    return results

def find_intersection_T(curve1, curve2, T):
    i = np.where(np.diff(np.sign(curve1-curve2)) != 0)[0][0]

    return T[i] + (T[i+1]-T[i])*(curve2[i]-curve1[i])/((curve1[i+1]-curve1[i])-(curve2[i+1]-curve2[i]))