"""Astrophysical conversions: magnitude, luminosity, cooling, energy."""

import numpy as np
from numba import njit, prange
from astropy import constants as const
from astropy import units

from .statistics import getEnclosedMass

# astropy ships no stubs for its constants module.
L_SUN_IN_W = const.L_sun.to(units.W).value  # pyright: ignore

# The absolute bolometric magnitude of the Sun, from the IAU 2015 nominal
# values of the solar luminosity and of the zero point (4.74 mag).
M_BOL_SUN = -2.5 * np.log10(
    L_SUN_IN_W / const.L_bol0.to_value(units.W))  # pyright: ignore

# The absolute magnitude of the Sun in each band, and the relative width of
# the band (Delta nu / nu). The magnitudes are from Willmer (2018) Table 3:
# U, B and V are Johnson and K is 2MASS Ks, in the Vega system; g, r, i and
# z are SDSS in the AB system, the same two systems as the TNG
# GFM_StellarPhotometrics. The widths are approximate, after the filter
# compilation of Bessell (1979) and of Schneider et al. (1983), because the
# exact value depends on the filter curve that produced the magnitudes.
_SUN_ABSOLUTE_MAGNITUDE = {
    'U': (5.61, 0.15), 'B': (5.44, 0.22), 'V': (4.81, 0.16),
    'K': (3.27, 0.23), 'g': (5.11, 0.14), 'r': (4.65, 0.14),
    'i': (4.53, 0.16), 'z': (4.50, 0.13),
}


def absoluteMagnitudeToLuminosity(magnitude, band):
    """Turn absolute magnitudes into a band luminosity [W].
    (The band luminosity is nu*L_nu times the relative width of the band, so
    it stays below the bolometric luminosity of the Sun.)
    """
    m_sun, width = _SUN_ABSOLUTE_MAGNITUDE[band]
    # the solar luminosity in this band [W]
    sun = 10.**((m_sun - M_BOL_SUN) / -2.5) * width * L_SUN_IN_W
    return 10.**((np.asanyarray(magnitude) - m_sun) / -2.5) * sun * units.W


# const.G in kpc^3/(Msun s^2): the unit system of the two functions below,
# which read the masses as Msun and the positions as kpc
_G_IN_KPC_MSUN = const.G.to_value(  # pyright: ignore
    units.kpc**3 / (units.M_sun * units.s**2))
_ENERGY_UNIT = units.M_sun * units.kpc**2 / units.s**2

# const.G in kpc (km/s)^2/Msun, which turns masses in Msun and distances in
# kpc into (km/s)^2, and circular angular momenta into kpc km/s
_G_IN_KPC_KMS2_PER_MSUN = const.G.to_value(  # pyright: ignore
    units.kpc * (units.km / units.s)**2 / units.M_sun)


@njit
def _getIthPartGravitationalEnergy(masses, re_coor, i, softening):
    """Calculate the kernel of the gravitational energy of the i-th particle,
    using the Plummer gravity softening.
    See https://en.wikipedia.org/wiki/Plummer_model
    """
    total = 0.
    for j in range(len(masses)):
        if j != i:
            dx = re_coor[i, 0] - re_coor[j, 0]
            dy = re_coor[i, 1] - re_coor[j, 1]
            dz = re_coor[i, 2] - re_coor[j, 2]
            total -= masses[j] / np.sqrt(
                dx**2. + dy**2. + dz**2. + softening**2.)
    return total


@njit(parallel=True)
def _getPartsGravitationalEnergy(masses, re_coor, softening):
    """Return the kernel of every particle."""
    energy = np.empty(len(masses), dtype=np.float64)
    for i in prange(len(masses)):
        energy[i] = _getIthPartGravitationalEnergy(
            masses, re_coor, i, softening)
    return energy


def getPartsGravitationalEnergy(masses, re_coor, softening=1e-12):
    """Return the gravitational energy of every particle.

    U_i = -G m_i sum_{j != i} m_j / sqrt(r_ij^2 + softening^2), in
    Msun kpc^2/s^2, with the masses and the relative positions read as Msun
    and kpc. Every pair appears once from each end, so the sum over i is
    twice the total energy of the system. The softening enters in
    quadrature, as in the Plummer model, so that no separation vanishes.

    TNG softens gravity with the cubic spline of Monaghan & Lattanzio
    (1985) instead, whose force is Newtonian beyond 2.8 times the quoted
    softening length and whose potential at zero lag is -G m / softening,
    the same depth as the Plummer form at that length: this is why TNG
    quotes the length as a Plummer equivalent one (Pillepich et al. 2018,
    section 2.2.5). The two kernels agree at zero lag and far beyond the
    softening length, and part in between, so the difference shows only for
    close pairs.
    """
    masses = np.asarray(
        units.Quantity(masses, units.M_sun).to_value(units.M_sun),
        dtype=np.float64)
    re_coor = np.asarray(
        units.Quantity(re_coor, units.kpc).to_value(units.kpc),
        dtype=np.float64)
    softening = np.asarray(
        units.Quantity(softening, units.kpc).to_value(units.kpc)).item()
    kernel = _getPartsGravitationalEnergy(masses, re_coor, softening)
    return _G_IN_KPC_MSUN * masses * kernel * _ENERGY_UNIT


def getSphericallyAveragedPotential(masses, re_dist):
    """Return the potential at every particle, for the mass profile taken
    as spherical shells, in (km/s)^2.

    Phi_i = -G [M(<r_i)/r_i + sum_{r_j > r_i} m_j/r_j]: the mass inside a
    radius acts as if at the centre, and the mass outside as a shell. This
    is the spherically averaged counterpart of getPartsGravitationalEnergy,
    which sums over the true pairwise separations instead.
    """
    masses = np.asarray(
        units.Quantity(masses, units.M_sun).to_value(units.M_sun),
        dtype=np.float64)
    re_dist = np.asarray(
        units.Quantity(re_dist, units.kpc).to_value(units.kpc),
        dtype=np.float64)
    if np.any(re_dist <= 0.):
        raise ValueError(
            f're_dist must be positive, not {np.min(re_dist):.3g}: the '
            'potential at the centre of a shell is not defined.')
    order = np.argsort(re_dist)
    r, m = re_dist[order], masses[order]
    m_in = np.cumsum(m)
    tail = np.cumsum((m / r)[::-1])[::-1]
    potential = np.empty(masses.size)
    potential[order] = -_G_IN_KPC_KMS2_PER_MSUN * (m_in / r + tail - m / r)
    return units.Quantity(potential, units.km**2 / units.s**2)


def getCircularSpecificAngularMomentum(
        source_distances, source_masses, specific_energies):
    """Return the specific angular momentum of a circular orbit at each of
    the given specific energies, in the potential of the source particles,
    in kpc km/s. The distances and masses are read as kpc and Msun, and the
    specific energies as (km/s)^2.

    The method builds a table, then performs a lookup. The source particles
    first define a spherically averaged profile: the mass inside a radius,
    M(<r), and the potential there, Phi(r). Each radius then contributes one
    point to a curve in the (E, j) plane, parameterized by r: the circular
    orbit at that radius has specific energy

        E(r) = Phi(r) + v_circ(r)^2 / 2,

    and specific angular momentum

        j(r) = sqrt(G M(<r) r).

    Finally, each requested specific energy is looked up on this curve, and
    the corresponding j is returned. Where a cored potential folds the curve
    back and two radii share the same specific energy, the outer radius is
    chosen. (This is the angular momentum behind the orbital circularity of
    Abadi et al. 2003.)

    Above the outermost source particle, the whole mass lies inside, so the
    curve continues with the Kepler form,

        j(E) = G M_tot / sqrt(2 |E|).

    A specific energy below the innermost tabulated point is undefined as
    well, because the mass inside that radius is zero, and so its circular
    angular momentum is undefined. An unbound energy (E >= 0) has no circular
    orbit at all.

    The input specific energies usually come from the true particle
    potential, which is deeper and lumpier than the spherical average used
    to build the table. The circular-orbit criterion based on the two can
    therefore differ by a small amount.
    """
    source_distances = np.asarray(
        units.Quantity(source_distances, units.kpc).to_value(units.kpc),
        dtype=np.float64)
    source_masses = np.asarray(
        units.Quantity(source_masses, units.M_sun).to_value(units.M_sun),
        dtype=np.float64)
    unit = units.km**2 / units.s**2
    specific_energies = np.asarray(
        units.Quantity(specific_energies, unit).to_value(unit),
        dtype=np.float64)
    # a scalar energy comes back as a single value, an array as an array
    single = np.ndim(specific_energies) == 0
    specific_energies = np.atleast_1d(specific_energies)
    if source_distances.size == 0:
        raise ValueError(
            'source_distances is empty, so there is no potential to trace.')
    # the circular orbit at every source radius
    G = _G_IN_KPC_KMS2_PER_MSUN
    # the returned potential already carries (km/s)^2
    phi = getSphericallyAveragedPotential(
        source_masses, source_distances).value
    m_in = getEnclosedMass(source_distances, source_distances, source_masses)
    e_circ = phi + 0.5 * G * m_in / source_distances
    j_circ = np.sqrt(G * m_in * source_distances)
    # the largest angular momentum available at an energy or below (the
    # sort keeps the latter true where a cored potential folds e_circ back
    # down)
    order = np.argsort(e_circ)
    e_circ = e_circ[order]
    j_circ = np.maximum.accumulate(j_circ[order])
    # above the outermost particle only the total mass acts, on a Kepler
    # orbit
    kepler = specific_energies > e_circ[-1]
    result = np.full(specific_energies.size, np.nan)
    inside = ~kepler & np.isfinite(specific_energies)
    index = np.searchsorted(e_circ, specific_energies[inside],
                            side='right') - 1
    # The clip only keeps the index valid. Its lower end is the innermost
    # point, which holds no mass inside, so an energy below the curve gets a
    # zero angular momentum and the circularity built on it stays undefined.
    result[inside] = j_circ[np.clip(index, 0, j_circ.size - 1)]
    bound = kepler & (specific_energies < 0.)
    result[bound] = G * np.sum(source_masses) / np.sqrt(
        -2. * specific_energies[bound])
    result = result[0] if single else result
    return result * units.kpc * units.km / units.s


def getGravitationalEnergy(masses, re_coor, softening=1e-12):
    """Return the total gravitational energy of a system of particles.

    U = -G sum_{i < j} m_i m_j / r_ij = (1/2) sum_i U_i, in Msun kpc^2/s^2:
    the 1/2 cancels the double counting of the double sum behind U_i.
    """
    energy = getPartsGravitationalEnergy(masses, re_coor, softening)
    return 0.5 * np.sum(energy)


# the recipes that getCoolingTime() knows
COOLING_TIME_CONVENTIONS = ('zinger20', 'nelson')


def getCoolingTime(
        specific_energy, density, cooling_rate,
        hydrogen_massfrac=0.76, convention='zinger20'):
    """Return the net cooling time of gas cells [Gyr]; NaN where heating.

    'zinger20' is t_cool = U/(n_i n_e Lambda) of Zinger et al. (2020, MNRAS
    499, 768, Eq. 11), whose 1.37 prefactor takes the mean molecular weight
    as 0.58, the value of a fully ionised primordial gas. 'nelson' is the
    n_H^2 recipe of the reference script at
    https://www.tng-project.org/data/forum/topic/550/; its prefactor is
    1 / (1.37 X_H^2), so the ratio of the two is n_i n_e / n_H^2.
    """
    if convention == 'zinger20':
        # mu m_p^2 / ((1 + eps) chi X_H), taken as 1.37 by that section
        factor = 1.37 * const.m_p**2  # pyright: ignore
    elif convention == 'nelson':
        factor = const.m_p**2 / np.asanyarray(  # pyright: ignore
            hydrogen_massfrac)**2
    else:
        raise ValueError(
            f'convention must be one of {COOLING_TIME_CONVENTIONS}, '
            f'not {convention!r}')
    # the cooling rate is negative where the gas cools
    with np.errstate(divide='ignore', invalid='ignore'):
        t_cool = (specific_energy / (density * np.abs(cooling_rate))
                  * factor).to(units.Gyr)
    # a cell with net heating has no cooling time
    return np.where(cooling_rate < 0., t_cool.value, np.nan) * units.Gyr


def internalEnergyToTemperature(internal_energy, electron_abundance,
                                hydrogen_massfrac=0.76):
    """Turn the InternalEnergy of a TNG gas cell into a temperature [K].

    The recipe is the one of https://www.tng-project.org/data/docs/faq/#gen6:
    mu = 4 / (1 + 3 X_H + 4 X_H x_e) m_p, with gamma = 5/3 and X_H = 0.76.
    """
    mass_proton = np.float64(1.672622e-24)  # cgs
    gamma = 5. / 3.
    boltzmann = np.float64(1.380650e-16)  # cgs (erg/K)
    # unit system: the code units of a TNG run, in cgs; the names below are
    # the AREPO parameters that set them (see parameters.txt of a run)
    UnitLength_in_cm = 3.085678e21  # 1.0 kpc
    UnitMass_in_g = 1.989e43  # 1.0e10 solar masses
    UnitVelocity_in_cm_per_s = 1.0e5  # 1 km/sec
    # the unit of time is the unit of length over the unit of velocity, which
    # makes UnitEnergy / UnitMass 1e10, as that page says (its parenthetical
    # "UnitTime is 1 Gyr" would instead give 9.56e9)
    UnitTime_in_s = UnitLength_in_cm / UnitVelocity_in_cm_per_s
    UnitEnergy_in_cgs = (
        UnitMass_in_g * UnitLength_in_cm**2.0 / UnitTime_in_s**2.0)
    # mean molecular weight, in grams
    meanmolwt = (4.0 / (1.0 + 3.0 * hydrogen_massfrac
                        + 4.0 * hydrogen_massfrac * electron_abundance))
    meanmolwt *= mass_proton
    # temperature (K), in the order of the formula of that page
    temp = (internal_energy * (gamma - 1.0) / boltzmann
            * UnitEnergy_in_cgs / UnitMass_in_g * meanmolwt)
    return temp
