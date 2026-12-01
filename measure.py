from stat_tools import compute_error
import numpy as np

def measure_lattice(lattice, T, sample_count, thermalization_count):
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

    for i in range(T_points):
        lattice.T = T[i]
        print("Measuring T =", T[i])

        # do thermalization after changing temperature
        for _ in range(thermalization_count):
            lattice.update()

        m_samples = []
        energy_samples = []

        for _ in range(sample_count):
            lattice.update()

            m_samples.append(lattice.average_magnetization())
            energy_samples.append(lattice.average_site_energy())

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

    return {
        'm_abs': m_abs,
        'm_abs_err': m_abs_err,
        'm2': m_squared,
        'm2_err': m_squared_err,
        'm4': m_4th,
        'm4_err': m_4th_err,

        'energy': energy,
        'energy_err': energy_err,
        'energy2': energy_squared,
        'energy2_err': energy_squared_err,
    }