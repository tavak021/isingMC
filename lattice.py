import numpy as np

class Lattice:
    def __init__(self, width, dimension):
        if width % 2 != 0: raise ValueError("Odd lattice width breaks sublattice independence assumption")

        self.width = width
        self.dimension = dimension
        self.rng = np.random.default_rng()

        self.points = self.generate_lattice_ordered()
        self.masks = self.generate_masks()

        self.B = 0
        self.J = 1
        self.T = 1

    def generate_lattice_random(self):
        return self.rng.choice(np.array([-1, 1], dtype=np.int8), size=(self.width,)*self.dimension)

    def generate_lattice_ordered(self):
        return np.ones(shape=(self.width,)*self.dimension, dtype=np.int8)

    def generate_masks(self):
        mask = np.zeros(shape=self.points.shape, dtype=np.bool)
        for coords in np.ndindex(self.points.shape):
                if np.sum(coords) % 2 == 0:
                    mask[coords] = True

        return (mask, ~mask)

    def get_wrapped_coords(self, coords):
        return tuple(coord % self.width for coord in coords)

    def get_point(self, coords):
        return self.points[self.get_wrapped_coords(coords)]

    def set_point(self, coords, value):
        self.points[self.get_wrapped_coords(coords)] = value

    def compute_nn_sums(self):
        nn_sums = np.zeros(shape=self.points.shape, dtype=np.int8)
        for axis in range(self.dimension):
            nn_sums += np.roll(self.points, 1, axis=axis) + np.roll(self.points, -1, axis=axis)

        return nn_sums

    def average_site_energy(self):
        nn_sums = self.compute_nn_sums()
        site_energies = -0.5 * self.J * self.points * nn_sums - self.B * self.points

        return np.mean(site_energies)

    def average_magnetization(self):
        return np.mean(self.points)

    def correlation_function(self, r):
        correlations = np.zeros(self.points.shape)
        for axis in range(self.dimension):
            correlations += self.points * np.roll(self.points, r, axis=axis)

        return np.mean(correlations/self.dimension)

    def update(self):
        compare_array = self.rng.random(self.points.shape, dtype=np.float32)

        K = np.float32(self.J/self.T) if self.T != 0 else np.float32(np.inf)
        h = np.float32(self.B/self.T) if self.T != 0 else np.float32(np.inf)

        # do vectorized updates for each independent sublattice
        for mask in self.masks:
            delta_betaE = 2*self.points * (K * self.compute_nn_sums() + h) # energy associated with spin flips
            boltzmann_weights = np.exp(-delta_betaE)

            flips = np.where((compare_array < boltzmann_weights) & mask, -1, 1)

            self.points *= flips
         
    