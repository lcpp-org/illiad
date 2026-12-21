"""Ion launch state for Boris transport."""

import numpy as np

from .utilities.physical_constants import ELEMENTARY_CHARGE, KG_PER_AMU


class Ion:
    """Represents an ion in the magnetic field."""

    def __init__(self, init_XYZ, mass_amu, charge_z, maxlife=0.0):
        """
        Initializes a new ion particle with specified position, mass, charge, and lifetime.

        Args:
            init_XYZ (array-like): Initial position of the particle in Cartesian coordinates (x, y, z).
            mass_amu (float): Mass of the particle in atomic mass units (amu).
            charge_z (float): Charge of the particle in units of elementary charge (e).
            maxlife (float, optional): Maximum lifetime of the particle in seconds. Defaults to 0.0.

        Attributes:
            terminated (bool): Indicates if the particle has been terminated.
            pos0_XYZ (np.ndarray): Initial position as a NumPy array.
            vel0_XYZ (np.ndarray): Initial velocity, set to zero vector.
            maxLife (float): Maximum lifetime of the particle.
            charge (float): Particle charge in Coulombs.
            mass (float): Particle mass in kilograms.
            charge_mass_ratio (float): Ratio of charge to mass.
            pos_XYZ (list): List to store particle positions over time.
        """
        self.terminated = False

        self.pos0_XYZ = np.asarray(init_XYZ)
        self.vel0_XYZ = np.zeros(3, dtype=np.float32)
        self.maxLife = maxlife

        self.charge = charge_z * ELEMENTARY_CHARGE
        self.mass = mass_amu * KG_PER_AMU
        self.charge_mass_ratio = self.charge / self.mass

        self.pos_XYZ = []

    def initVelocity(self, v0_XYZ):
        """Initializes the velocity of the ion particle."""
        self.vel0_XYZ = np.asarray(v0_XYZ)
        self.vel_XYZ = self.vel0_XYZ

    def initOutput(self, dt, tmax):
        #N = tmax // dt + 1
        #self.pos_XYZ = np.empty([int(N), 3]) #size output array
        #self.pos_XYZ = []
        pass

    def setPosition(self, index, value):
        """Sets the position of the particle at a specific index."""
        #self.pos_XYZ[index] = np.copy(value)
        self.pos_XYZ.append(value)

    def setVelocity(self, index, value):
        """Sets the velocity of the particle at a specific index."""
        #self.vel_XYZ[index] = np.copy(value)
        self.vel0_XYZ = np.copy(value)
