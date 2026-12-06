"""
Process the data of a certain subhalo in the IllustrisTNG simulations.
"""


import numpy as np
import warnings
from scipy import optimize
from functools import cached_property
from typing import Any
from astropy import units
from astropy import constants as const
import illustris_python as il
from ..tools import parallelFunction
from ..tools import processingPbcRelativeCoord
from ..tools import log10
from ..tools import getAngleBetween
from ..tools import getPartsGravitationalEnergy
from ..tools import lengthUnit
from ..accessdata.online import getSimCosmology
from ..accessdata.online import getSnapPhySoftening
from ..accessdata.auto import getSnapHeader
from ..accessdata.auto import getSnapRedshift
from ..accessdata.auto import getSnapLookbackTime
from ..accessdata.auto import getSnapNumByLookbackTime
from ..accessdata.auto import getHaloInfo
from ..suppldata.local import getSubhaloStellarCirc
from ..suppldata.local import getSubhaloStellarAssembly
from .group import Group
from .group import _NAMED_RADII
from .group import _processingWithinCkpch
from .groupdataaccess import SubhaloDataAccess
from .halo import Halo
from .particles import _CIRCULARITY_DEFINITIONS


# the sets of particles that getPartsEnergy() can take the potential from
_POTENTIAL_SOURCES = ('subhalo', 'halo')

# the definitions of a merger mass ratio: the prefix of its column, capitalized
_MASS_RATIO_DEFINITIONS = ('maxPast', 'tmax')
_MISALIGNMENT_WEIGHT_DEFINITIONS = ('insitu', 'growth')


def _getBranchInTree(tree, index, partType, massType):
    """ Get the masses and the snapshots along the branch at one row. """
    # the branch is a contiguous run of SubhaloIDs, so it is a contiguous
    # run of rows too
    branch_size = (
        tree['MainLeafProgenitorID'][index] - tree['SubhaloID'][index] + 1)
    rows = slice(index, index + branch_size)
    masses = tree[massType][rows]
    if massType.endswith('Type'):
        masses = masses[:, il.util.partTypeNum(partType)]
    return masses, tree['SnapNum'][rows]


def _getMaxPastMassInTree(tree, index, partType, massType):
    """ Get the maximum mass along the branch at one row of a merger tree. """
    masses, _ = _getBranchInTree(tree, index, partType, massType)
    return np.max(masses)


class Subhalo(SubhaloDataAccess, Group):

    def __init__(self, simName, snapnum, sfid):
        SubhaloDataAccess.__init__(self, simName, snapnum, sfid)
        Group.__init__(self, simName, snapnum)

    # OOP: Encapsulation, Inheritance, Polymorphism

    # basic

    @cached_property
    def center_position(self):
        """ The center of the subhalo [ckpc/h]. """
        return np.array(self.info['SubhaloPos'])

    @cached_property
    def center_velocity(self):
        """ The center velocity of the subhalo [km/s]. """
        return np.array(self.info['SubhaloVel'])

    # particles: load

    def getParts(self, partType, **kwargs):
        """ Get the basic data of particles. """
        kwargs.setdefault('R200_ckpch', self.fofinfo['Group_R_Crit200'])
        kwargs.setdefault(
            'Re_ckpch', self.info['SubhaloHalfmassRadType'][
                il.util.partTypeNum('stars')])
        # OOP: Polymorphism
        data = Group.getParts(self, partType=partType, **kwargs)
        return data

    # particles: physical properties

    def getPartsEnergy(self, parts, potential_source='subhalo'):
        """ Get the kinetic energy, gravitational potential energy, and total
        mechanical energy of every particle, as the kinetic_energy,
        gravitational_energy and mechanical_energy of the returned instance.
        (All in [Msun km^2/s^2].)

        potential_source='subhalo' takes the potential from the particles of
        this subhalo alone, and 'halo' from those of its host FoF halo.
        The potential uses the collisionless softening of the snapshot, which
        dark matter, stars and wind particles share, while gas cells and black
        holes soften differently, so calculated result is an approximation.
        According to the Subfind algorithm (Springel+2001, Dolag+2009), the
        'subhaloes' are defined as gravitationally self-bound structures, so
        'subhalo' should be enough for most purposes, while 'halo' adds e.g.,
        the tidal field of the host, if one wants to analyze the energy of
        particles in the context of the host halo. """
        # if no particles, return directly
        if parts['count'] == 0:
            return parts
        # the parts need their IDs to find their entry in the source set
        if 'ParticleIDs' not in parts:
            raise ValueError(
                'parts has no ParticleIDs: the potential of the source set '
                'has to be matched to these particles.')
        # the potential of every particle of the source set
        if potential_source == 'subhalo':
            owner = self
        elif potential_source == 'halo':
            owner = self.getFoFHaloInstance()
        else:
            raise ValueError(
                'potential_source must be one of '
                f'{_POTENTIAL_SOURCES}, not {potential_source!r}')
        # getAllParts() always carries ParticleIDs, so source.ids is not None
        source = owner.getPartsInstance(
            owner.getAllParts(flatten=True), with_unit=True)
        source_potential = (getPartsGravitationalEnergy(
            source.masses, source.re_coor,
            softening=getSnapPhySoftening(self.simName, self.snapnum))
            / source.masses)
        # prepare
        particles = self.getPartsInstance(
            parts, with_unit=True, input_enclosed_mass=False,
            center='object')
        # kinetic energy
        particles.kinetic_energy = (
            (1. / 2.) * particles.masses
            * np.linalg.norm(particles.re_vel, axis=1)**2.)
        # gravitational potential energy
        potential = np.full(
            particles.ids.size, np.nan) * source_potential.unit
        _, comm1, comm2 = np.intersect1d(
            particles.ids, source.ids, return_indices=True)
        potential[comm1] = source_potential[comm2]
        particles.gravitational_energy = potential * particles.masses
        # total mechanical energy
        particles.mechanical_energy = (
            particles.kinetic_energy + particles.gravitational_energy)
        # convert to [Msun km^2/s^2]
        unit = units.Msun * units.km**2 / units.s**2
        particles.kinetic_energy = particles.kinetic_energy.to(unit)
        particles.gravitational_energy = (
            particles.gravitational_energy.to(unit))
        particles.mechanical_energy = particles.mechanical_energy.to(unit)
        return particles

    def getPartsBindingEnergy(self, parts, potential_source='subhalo'):
        """ Get the binding energy of every particle, i.e.,
        the minimum amount of energy required to completely remove the particle
        from the gravitational binding of the current system to infinity,
        with its velocity reduced to zero
        (See https://en.wikipedia.org/wiki/Gravitational_binding_energy).
        To compare the binding among particles, the returned binding energy is
        normalized by the particle mass, i.e., -(total mechanical energy)/mass,
        in [km^2/s^2], as the binding_energy of the returned instance.

        The binding energy is the opposite of the total mechanical energy, so
        it is positive for a bound particle and negative for an unbound one.
        By the Subfind definition, all particles of a subhalo should be bound.
        Here, however, a few particles inside the subhalo may be assigned a
        negative binding energy. This is mainly because: (1) the softening
        used is an approximation; (2) the Hubble flow and the gas thermal
        energy are not included in the calculation; and (3) the calculation
        here is a single-pass calculation, whereas Subfind iterates. See
        Springel et al. 2001, section 4.2 for more details.
        """
        if parts['count'] == 0:
            return parts
        particles = self.getPartsEnergy(
            parts, potential_source=potential_source)
        particles.binding_energy = -particles.mechanical_energy
        particles.binding_energy /= particles.masses
        return particles

    # particles: stars properties

    def getStarsBirthOrigin(
            self, parallel=True, n_jobs=-1, backend='loky', **kwargs):
        """ Get whether each star was born in the main progenitor branch,
        (i.e., in-situ or ex-situ),
        and its distance to that progenitor's center at birth [kpc].
        (The tree starts the branch at the first snapshot where it identifies
        a progenitor, so a star born earlier stays nan.)
        """
        stars = self.getRealStars(**kwargs)
        if stars['count'] == 0:
            stars['BirthInSitu'] = np.array([], dtype=float)
            stars['BirthReDist'] = np.array([], dtype=float)
            return stars
        tree_mpb = self.getTree('sublink_mpb')
        # if the star's birth snapshot is earlier than the earliest snapshot of
        # the tree, it is considered untraceable
        trackable = getSnapNumByLookbackTime(
            self.simName, stars['BirthLookbackTime']) \
            >= tree_mpb['SnapNum'].min()

        # in-situ stars, i.e. those born in a progenitor of the branch
        def get_born_stars(simName, snapnum, sfid):
            """ For a given progenitor, get the stars born at its snapshot, and
            return their IDs and distances to the progenitor's center at birth.
            """
            main_prog = Subhalo(simName, snapnum, sfid)
            born = main_prog.getStarsBornAtSnapshot(snapnum)
            if born['count'] == 0:
                return np.array([], dtype=int), np.array([], dtype=float)
            cosmo = main_prog.cosmology
            re_coor = processingPbcRelativeCoord(
                born['Coordinates'] - main_prog.center_position,
                main_prog.getSimMeta()['boxsize'])  # ckpc/h
            re_dist = np.linalg.norm(re_coor, axis=1) \
                * lengthUnit(cosmo.h, main_prog.header['Time'])  # kpc
            return born['ParticleIDs'].astype(int), \
                re_dist.to_value(units.kpc)

        inputs = [(self.simName, int(snapnum), int(sfid))
                  for snapnum, sfid in zip(tree_mpb['SnapNum'],
                                           tree_mpb['SubfindID'])]
        outputs = parallelFunction(
            get_born_stars, inputs,
            parallel=parallel, n_jobs=n_jobs, backend=backend)
        born_ids = np.concatenate(
            [output[0] for output in outputs], dtype=int) \
            if outputs else np.array([], dtype=int)
        born_re_dists = np.concatenate(
            [output[1] for output in outputs], dtype=float) \
            if outputs else np.array([], dtype=float)

        # in-situ or ex-situ
        # 'BirthInSitu': 1 for in-situ, 0 for ex-situ, nan for untraceable
        stars['BirthInSitu'] = np.zeros(stars['count'])
        stars['BirthReDist'] = np.full(stars['count'], np.nan)
        _, comm1, comm2 = np.intersect1d(
            stars['ParticleIDs'], born_ids, return_indices=True)
        stars['BirthInSitu'][comm1] = 1.
        stars['BirthReDist'][comm1] = born_re_dists[comm2]
        stars['BirthInSitu'][~trackable] = np.nan
        return stars

    def getWhenStarsEnterMainProgenitorBranch(
            self, parallel=True, n_jobs=-1, backend='loky', **kwargs):
        """ Get the snapshot in which each real star became a member of the
        main progenitor branch, with the redshift and the lookback time of
        that snapshot [Gyr].
        (A star that never joins the branch gets -1, and the redshift and the
        lookback time of its snapshot stay nan.)
        """
        stars = self.getRealStars(**kwargs)
        if stars['count'] == 0:
            return {
                'ParticleIDs': np.array([], dtype=int),
                'EnterMainBranchSnapNum': np.array([], dtype=int),
                'EnterMainBranchRedshift': np.array([], dtype=float),
                'EnterMainBranchLookbackTime': np.array([], dtype=float)}
        tree_mpb = self.getTree('sublink_mpb')

        def get_stars_id(simName, snapnum, sfid):
            """ Get the IDs of the stars of this progenitor. """
            parts = Subhalo(simName, snapnum, sfid).getParts(
                'stars', fields=['ParticleIDs'])
            return np.asarray(parts.get('ParticleIDs', []), dtype=int)

        inputs = [(self.simName, int(snapnum), int(sfid))
                  for snapnum, sfid in zip(tree_mpb['SnapNum'],
                                           tree_mpb['SubfindID'])]
        outputs = parallelFunction(
            get_stars_id, inputs,
            parallel=parallel, n_jobs=n_jobs, backend=backend)
        # from the earliest snapshot on, the first snapshot that holds a star
        # is the one the star joined the main progenitor branch
        enter_snapnums = np.full(stars['count'], -1, dtype=int)
        for snapnum, star_ids in sorted(
                zip(tree_mpb['SnapNum'], outputs)):
            joined = (enter_snapnums < 0) \
                & np.isin(stars['ParticleIDs'], star_ids)
            enter_snapnums[joined] = snapnum
        snapnums = [snapnum for snapnum in np.unique(enter_snapnums)
                    if snapnum >= 0]
        redshift = {snapnum: getSnapRedshift(self.simName, int(snapnum))
                    for snapnum in snapnums}
        lookback_time = {
            snapnum: getSnapLookbackTime(self.simName, int(snapnum))
            for snapnum in snapnums}
        return {
            'ParticleIDs': stars['ParticleIDs'],
            'EnterMainBranchSnapNum': enter_snapnums,
            'EnterMainBranchRedshift': np.array([
                redshift.get(snapnum, np.nan) for snapnum in enter_snapnums]),
            'EnterMainBranchLookbackTime': np.array([
                lookback_time.get(snapnum, np.nan)
                for snapnum in enter_snapnums]),
        }

    # kinematic

    def getPartsCircularities(self, partType, definition='scannapieco',
                              **kwargs):
        """ Get the circularities of the particles, as the circularities of
        the returned instance. (See Particles.getCircularities. The
        definition by energy needs the potential of the subhalo, so it costs
        an O(N^2) pass over it.) """
        parts = self.getParts(partType, **kwargs)
        if parts['count'] == 0:
            return parts
        if definition == 'scannapieco':
            particles = self.getPartsInstance(
                parts, with_unit=True, input_enclosed_mass=True)
            source = None
        elif definition == 'abadi':
            particles: Any = self.getPartsEnergy(
                parts, potential_source='subhalo')
            # the energy and the circular orbit must come from the same
            # potential, so the profile is that of the whole subhalo
            source = self.getPartsInstance(
                self.getAllParts(flatten=True), with_unit=True)
        else:
            raise ValueError(
                'definition must be one of '
                f'{_CIRCULARITY_DEFINITIONS}, not {definition!r}')
        particles.circularities = particles.getCircularities(
            definition, source)
        return particles

    def getKinematicBulgeFraction(self, partType, **kwargs):
        """ Get the kinematic bulge fraction of this subhalo for one
        particle type. (See Particles.getKinematicBulgeFraction.) """
        parts = self.getParts(partType, **kwargs)
        if parts['count'] == 0:
            return np.nan
        # only the sign of jz: no M(<r) and no physical units needed
        particles = self.getPartsInstance(parts)
        return particles.getKinematicBulgeFraction()

    def getKinematicDiscFraction(self, partType, circ_lower_limit=0.7,
                                 **kwargs):
        """ Get the kinematic disc fraction of this subhalo for one particle
        type. (See Particles.getKinematicDiscFraction.) """
        parts = self.getParts(partType, **kwargs)
        if parts['count'] == 0:
            return np.nan
        # the circularity needs M(<r), and sqrt(G M(<r) r) carries units
        particles = self.getPartsInstance(
            parts, with_unit=True, input_enclosed_mass=True)
        return particles.getKinematicDiscFraction(
            circ_lower_limit=circ_lower_limit)

    def getKinematicKappa(self, partType, **kwargs):
        """ Get the kappa parameter (the rotational kinetic energy over the
        total kinetic energy) of this subhalo for one particle type. (See
        Particles.getKinematicKappa.) """
        parts = self.getParts(partType, **kwargs)
        if parts['count'] == 0:
            return np.nan
        # a ratio of kinetic energies, so the units cancel out
        particles = self.getPartsInstance(parts)
        return particles.getKinematicKappa()

    def getStarFormationMisalignmentAngle(
            self, within_ckpch='R200', **kwargs):
        """ Get the star-formation misalignment angle [degree] (i.e., the angle
        between the angular momentum direction of cold gas and stars.).
        (See Zeng et al. 2024 for details. Both angular momenta are measured
        about the center of the object, unless the caller passes center.) """
        # the two angular momenta need the same center, so set it once here
        kwargs.setdefault('center', 'object')
        L_stars = self.getAngularMomentum(
            partType='stars', onlyRealStars=True, within_ckpch=within_ckpch,
            specific=True, with_unit=False, norm=False, **kwargs)
        L_sfgas = self.getAngularMomentum(
            partType='gas', onlySFingGas=True, within_ckpch=within_ckpch,
            specific=True, with_unit=False, norm=False, **kwargs)
        misalignment_angle = getAngleBetween(
            L_stars, L_sfgas, angle_unit='degree').value
        return misalignment_angle

    def getStarFormationMassWeightedMisalignmentAngle(
            self, definition='insitu', within_ckpch='R200',
            parallel=True, n_jobs=-1, backend='loky', **kwargs):
        """ Get the mass-weighted star-formation misalignment angle [degree]
        over the main progenitor branch of this subhalo. The weight of a
        snapshot is the stellar mass formed between it and the previous
        one, so 'insitu' counts the stars that formed in the branch and
        survive today, and 'growth' counts the stellar mass growth between
        the two snapshots, which is the form of Zeng et al. 2024 apart from
        the division by the sum of the weights of the rows that have an
        angle. Note that this can be negative when the galaxy loses stars.
        The angle measures how misaligned the star formation of a galaxy built
        in situ was; for an ex-situ dominated galaxy, whose stars mostly formed
        elsewhere, thus this misalignment angle means little.
        """
        if definition not in _MISALIGNMENT_WEIGHT_DEFINITIONS:
            raise ValueError(
                'definition must be one of '
                f'{_MISALIGNMENT_WEIGHT_DEFINITIONS}, not {definition!r}')
        tree = self.getTree('sublink_mpb')

        def get_angle(simName, snapnum, sfid):
            subhalo = Subhalo(simName, snapnum, sfid)
            return (subhalo.lookbacktime,
                    subhalo.getStarFormationMisalignmentAngle(
                        within_ckpch=within_ckpch, **kwargs))

        inputs = [(self.simName, int(snapnum), int(sfid))
                  for snapnum, sfid in zip(tree['SnapNum'],
                                           tree['SubfindID'])]
        outputs = parallelFunction(
            get_angle, inputs,
            parallel=parallel, n_jobs=n_jobs, backend=backend)
        lookbacktimes = np.array([output[0] for output in outputs],
                                 dtype=float)
        angles = np.array([output[1] for output in outputs], dtype=float)
        # one weight per interval between two snapshots of the branch
        if definition == 'growth':
            mass = tree['SubhaloMassType'][:, il.util.partTypeNum('stars')]
            # the z = 0 mass is the denominator, so a galaxy without stars
            # has no growth fraction
            if not mass[0] > 0.:
                return np.nan
            weights = (mass[:-1] - mass[1:]) / mass[0]
            angles = angles[:-1]
        else:
            stars = self.getStarsBirthOrigin(
                within_ckpch=within_ckpch, parallel=parallel,
                n_jobs=n_jobs, backend=backend)
            # an empty selection holds no mass, so it has no fraction either
            if stars['count'] == 0:
                return np.nan
            # BirthInSitu holds 1., 0. or nan, so any threshold in (0, 1)
            # picks the stars that formed in the branch
            keep = stars['BirthInSitu'] > 0.5
            birth = stars['BirthLookbackTime'][keep]
            masses = stars['Masses'][keep]
            if len(birth) == 0:
                return np.nan
            bins = np.append(lookbacktimes, np.inf)
            weights = np.array([np.sum(masses[(birth >= bins[idx])
                                              & (birth < bins[idx + 1])])
                                for idx in range(len(lookbacktimes))])
            weights = weights / np.sum(weights)
        valid = np.isfinite(angles) & np.isfinite(weights)
        if not np.any(valid):
            return np.nan
        # the weights of the rows that have an angle; they can be negative
        # when the galaxy loses stars, so a non-positive total leaves no mean
        total = np.sum(weights[valid])
        if not total > 0.:
            return np.nan
        return float(np.sum((weights * angles)[valid]) / total)

    # environment

    def getVolumeNumberDensity(
            self, N_gal=10,
            log_stellar_mass_lower_limit=10.,
            all_subhaloes_this_snap=None):
        """ Get the volume number density of galaxies in physical (Mpc/h)^-3,
        from the distance to the N_gal-th nearest neighbour. (Needs the whole
        subhalo catalog of this snapshot; pass all_subhaloes_this_snap to
        avoid reading it once per galaxy. See Cappellari et al. 2011.) """
        cosmo = getSimCosmology(self.simName)
        header = getSnapHeader(self.simName, self.snapnum)
        if all_subhaloes_this_snap is None:
            all_subhaloes = il.groupcat.loadSubhalos(
                self.basePath, self.snapnum,
                fields=['SubhaloFlag', 'SubhaloPos', 'SubhaloMassType'])
        else:
            all_subhaloes = all_subhaloes_this_snap
        masses = all_subhaloes['SubhaloMassType'][
            :, il.util.partTypeNum('stars')]  # 1e10Msun/h
        masses = masses * (1e10 / cosmo.h)  # Msun
        # the sample of the paper, without the galaxy under consideration,
        # which sits at the row of its subhalo ID
        cond = (all_subhaloes['SubhaloFlag'] != 0)
        cond &= (masses >= 10.**log_stellar_mass_lower_limit)
        cond[self.sfid] = False
        if np.sum(cond) < N_gal:
            return np.nan
        re_coor = all_subhaloes['SubhaloPos'][cond] - self.info['SubhaloPos']
        box_length = self.getSimMeta()['boxsize']  # ckpc/h
        re_coor = processingPbcRelativeCoord(re_coor, box_length)
        re_dist = np.linalg.norm(re_coor, axis=1)  # ckpc/h
        re_dist = re_dist * header['Time']  # kpc/h
        re_dist = re_dist * 1e-3  # Mpc/h
        r_volume = np.partition(re_dist, N_gal - 1)[N_gal - 1]
        return N_gal / ((4. / 3.) * np.pi * (r_volume**3.))

    def getNeighborsID(self, within_radius, all_subhaloes_this_snap=None):
        """ Get the Subfind IDs of the subhaloes within within_radius, in
        comoving ckpc/h.
        (Needs the whole subhalo catalog of this snapshot. Pass
        all_subhaloes_this_snap to avoid reading it once per galaxy.)
        """
        if all_subhaloes_this_snap is None:
            # a single field comes back as an array, not as a dict
            positions = il.groupcat.loadSubhalos(
                self.basePath, self.snapnum, fields=['SubhaloPos'])
        else:
            positions = all_subhaloes_this_snap['SubhaloPos']
        box_length = self.getSimMeta()['boxsize']  # ckpc/h
        re_coor = processingPbcRelativeCoord(
            positions - self.info['SubhaloPos'], box_length)
        re_dist = np.linalg.norm(re_coor, axis=1)
        neighbors_id = np.flatnonzero(re_dist <= within_radius)
        # the catalog index is the Subfind ID, and this subhalo is not a
        # neighbour of itself
        return neighbors_id[neighbors_id != self.sfid]

    # host FoF halo

    def isCentral(self):
        """ Is this subhalo the central galaxy (primary subhalo)
        of its host FoF halo? """
        return bool(self.sfid == self.fofinfo['GroupFirstSub'])

    def getFoFHaloInfo(self):
        """ Get the group catalog information
        of the host FoF halo of this subhalo. """
        fofid = self.info['SubhaloGrNr']
        return getHaloInfo(self.simName, self.snapnum, fofid)

    @cached_property
    def fofinfo(self):
        return self.getFoFHaloInfo()

    def getFoFHaloInstance(self):
        """ Create a Halo instance of the host FoF halo of this subhalo. """
        fofid = self.info['SubhaloGrNr']
        halo = Halo(self.simName, self.snapnum, fofid)
        return halo

    def getSpinParameter(self, warning=False):
        """
        Get the spin parameter of the host fof halo.
        (only calculate for central subhalo)
        """
        if self.isCentral():
            halo = self.getFoFHaloInstance()
            return halo.getSpinParameter()
        else:
            if warning:
                warnings.warn(
                    f'[{self.simName} {self.snapnum:d} {self.sfid:d}] is not '
                    'the central subhalo of its host FoF halo, so it has no '
                    'spin parameter.', stacklevel=2)
            return np.nan

    def getVirialParameters(self, warning=False):
        """
        Get the 'virial' parameters of the FoF halo of this subhalo.
        (For details refer to Zinger et al. 2020 doi:10.1093/mnras/staa2607)
        """
        if self.isCentral():
            halo = self.getFoFHaloInstance()
            return halo.getVirialParameters()
        else:
            if warning:
                warnings.warn(
                    f'[{self.simName} {self.snapnum:d} {self.sfid:d}] is not '
                    'the central subhalo of its host FoF halo, so it has no '
                    'virial parameters.', stacklevel=2)
            return {}

    # merger tree

    def inTree(self):
        """ Check if this subhalo is in any tree. For details see:
        https://github.com/illustristng/illustris_python/blob/master/illustris_python/sublink.py
        https://www.tng-project.org/data/forum/topic/122/warning-empty-return-subhalo-i-at-snapnum-j-not-in/
        """
        try:
            self.getTree('sublink_mpb')
        except ValueError:
            return False
        return True

    def getMainLeafProgenitor(self):
        """ The last progenitor along the main progenitor branch, i.e. the
        earliest progenitor. """
        tree_mpb = self.getTree('sublink_mpb')
        # illustris_python lists the main progenitor branch from this
        # subhalo back in time, so the earliest progenitor is the last row
        return int(tree_mpb['SnapNum'][-1]), int(tree_mpb['SubfindID'][-1])

    def getMainProgenitor(self):
        """ The main progenitor (first progenitor) of this subhalo, i.e. the
        "most massive" one, or (-1, -1) if it has none. """
        tree_mpb = self.getTree('sublink_mpb')
        if len(tree_mpb['SnapNum']) < 2:
            return -1, -1
        # this subhalo itself holds the first row of its own branch
        return int(tree_mpb['SnapNum'][1]), int(tree_mpb['SubfindID'][1])

    def getDescendant(self):
        """ The descendant of this subhalo, or (-1, -1) if it has none. """
        tree_mdb = self.getTree('sublink_mdb')
        if len(tree_mdb['SnapNum']) < 2:
            return -1, -1
        # illustris_python lists the main descendant branch down to this
        # subhalo, which holds the last row, so the descendant is the row
        # before it
        return (int(tree_mdb['SnapNum'][-2]),
                int(tree_mdb['SubfindID'][-2]))

    def getProgenitorsID(self, target_snapnum,
                         only_main=True, idType='SubfindID'):
        """ Get the Subfind ID(s) of the progenitor(s) of this subhalo at a
        snapshot. (only_main reads the main progenitor branch, one subhalo
        per snapshot, and returns -1 when the snapshot is outside it; else
        it reads the whole tree and returns an array, empty when there is
        none.) """
        tree = self.getTree('sublink_mpb' if only_main else 'sublink')
        ids = tree[idType][tree['SnapNum'] == target_snapnum]
        if only_main:
            return int(ids[0]) if ids.size else -1
        return ids

    def getWhenAlwaysCentral(self):
        """ Get the snapshot, redshift and lookback time [Gyr] since which
        this subhalo has always been the central of its FoF halo. (NaN for a
        satellite. When the whole branch is central, the answer is the first
        snapshot of the branch, so the true time is that snapshot or
        earlier.) """
        if self.isCentral():
            cosmo = getSimCosmology(self.simName)
            tree_mpb = self.getTree('sublink_mpb')
            is_central = (
                tree_mpb['SubfindID'] == tree_mpb['GroupFirstSub'])
            # central at this snapshot and at every snapshot after it
            always = np.logical_and.accumulate(is_central)
            target_snapnum = int(tree_mpb['SnapNum'][always].min())
            target_redshift = getSnapHeader(
                self.simName, target_snapnum)['Redshift']
            target_lbtime = cosmo.lookback_time(target_redshift).value
            return target_snapnum, target_redshift, target_lbtime
        else:
            return np.nan, np.nan, np.nan

    def getIndexInTree(self, tree):
        """ Get the index of this subhalo in a given tree. (A subhalo that
        the tree does not hold raises a ValueError.) """
        cond = tree['SnapNum'] == self.snapnum
        cond &= tree['SubfindID'] == self.sfid
        index = np.flatnonzero(cond)
        if index.size == 0:
            raise ValueError(
                f'subhalo {self.sfid} at snapshot {self.snapnum} is not in '
                'the tree')
        return int(index[0])

    def getMaxPastMass(
            self, partType='stars', massType='SubhaloMassType',
            inputTree=None):
        """ Get the maximum past mass of a particle type, along the main
        branch of this subhalo. (inputTree, when given, is the whole tree
        that holds this subhalo; default reads the main progenitor branch.)
        https://www.tng-project.org/data/docs/specifications/#sec4a
        https://github.com/illustristng/illustris_python/blob/master/illustris_python/sublink.py
        """
        if inputTree is not None:
            return _getMaxPastMassInTree(
                inputTree, self.getIndexInTree(inputTree),
                partType, massType)
        tree_mpb = self.getTree('sublink_mpb')
        return _getMaxPastMassInTree(
            tree_mpb, self.getIndexInTree(tree_mpb), partType, massType)

    def getBasicMergerHistory(
            self, partType='stars', massType='SubhaloMassType',
            minLogMainProgMaxPastMass=8.):
        """ Get the mergers along the main progenitor branch of this subhalo
        whose main progenitor reaches a minimum maximum past mass, given as
        log10 of Msun. (Each merger on the MPB is reported as a pair of
        subhaloes, filling one row of parallel arrays:

        WhenMergerMainProgSnapNum, WhenMergerMainProgSubfindID,
        WhenMergerNextProgSnapNum, WhenMergerNextProgSubfindID,
        WhenMergerMainProgMaxPast<PartType>Mass,
        WhenMergerNextProgMaxPast<PartType>Mass,
        WhenMergerMaxPast<PartType>MassRatio,
        WhenMergerMainProgTmax<PartType>Mass,
        WhenMergerNextProgTmax<PartType>Mass,
        WhenMergerTmax<PartType>MassRatio,
        RootDescendantSnapNum, RootDescendantSubfindID

        The MaxPast columns hold each progenitor's maximum past mass, as
        il.sublink.maxPastMass() returns it and il.sublink.numMergers() uses
        it. The Tmax columns take both masses at t_max, the snapshot where the
        next progenitor (i.e., the secondary) reaches that maximum, which is
        the definition of Rodriguez-Gomez et al. (2015).
        For a merger whose main progenitor appears after t_max, it has no mass
        at that snapshot, so its Tmax mass and ratio are NaN.
        A mass ratio is stored as the smaller of the two masses over the
        larger one, so it lies in [0, 1]: it is 0 when the main progenitor
        carried no mass at t_max, and NaN when it had no row there.

        The walk is the one of il.sublink.numMergers(), which counts the
        mergers instead of keeping them. Also, it never leaves the main branch,
        so the mergers that other progenitors had are left out (see the issue
        below).
        https://github.com/illustristng/illustris_python/blob/master/illustris_python/sublink.py
        https://github.com/illustristng/illustris_python/issues/7
        """
        tree = self.getTree('sublink')
        index = self.getIndexInTree(tree)
        # one list per column of the two sides of a merger
        columns = {'MainProg': {'snap': [], 'sfid': [], 'mass': [],
                                'tmaxMass': []},
                   'NextProg': {'snap': [], 'sfid': [], 'mass': [],
                                'tmaxMass': []}}
        rootID = tree['SubhaloID'][index]
        # walk back the main progenitor branch
        fpID = tree['FirstProgenitorID'][index]
        while fpID != -1:
            fpIndex = index + (fpID - rootID)
            fpSnapNum = tree['SnapNum'][fpIndex]
            fpSubfindID = tree['SubfindID'][fpIndex]
            fpMasses, fpSnapnums = _getBranchInTree(
                tree, fpIndex, partType, massType)
            fpMass = np.max(fpMasses)
            # explore the branch of this progenitor
            npID = tree['NextProgenitorID'][fpIndex]
            while npID != -1:
                npIndex = index + (npID - rootID)
                npSnapNum = tree['SnapNum'][npIndex]
                npSubfindID = tree['SubfindID'][npIndex]
                npMasses, npSnapnums = _getBranchInTree(
                    tree, npIndex, partType, massType)
                # t_max: where the next progenitor reaches its own maximum
                peak = int(np.argmax(npMasses))
                npMass = npMasses[peak]
                tmax = npSnapnums[peak]
                # the main progenitor at that same snapshot
                atTmax = fpMasses[fpSnapnums == tmax]
                fpMassAtTmax = float(atTmax[0]) if atTmax.size else np.nan
                # both masses are non-zero
                if fpMass > 0. and npMass > 0.:
                    for name, snapnum, sfid, mass, tmaxMass in (
                            ('MainProg', fpSnapNum, fpSubfindID,
                             fpMass, fpMassAtTmax),
                            ('NextProg', npSnapNum, npSubfindID,
                             npMass, npMass)):
                        columns[name]['snap'].append(snapnum)
                        columns[name]['sfid'].append(sfid)
                        columns[name]['mass'].append(mass)
                        columns[name]['tmaxMass'].append(tmaxMass)
                npID = tree['NextProgenitorID'][npIndex]
            fpID = tree['FirstProgenitorID'][fpIndex]
        mergers = {}
        for name, column in columns.items():
            mergers[f'WhenMerger{name}SnapNum'] = np.array(
                column['snap'], dtype=int)
            mergers[f'WhenMerger{name}SubfindID'] = np.array(
                column['sfid'], dtype=int)
            mergers[f'WhenMerger{name}MaxPastMass'] = np.array(
                column['mass'], dtype=float)
            mergers[f'WhenMerger{name}TmaxMass'] = np.array(
                column['tmaxMass'], dtype=float)
        # the ratio of each definition, the smaller mass over the larger
        # one; a main progenitor with no mass at t_max leaves a ratio of 0,
        # one with no row there leaves NaN
        with np.errstate(divide='ignore', invalid='ignore'):
            for key in ('MaxPast', 'Tmax'):
                ratio = (mergers[f'WhenMergerNextProg{key}Mass']
                         / mergers[f'WhenMergerMainProg{key}Mass'])
                mergers[f'WhenMerger{key}MassRatio'] = np.minimum(
                    ratio, 1. / ratio)
        # with mass greater than the minimum value
        cosmo = getSimCosmology(self.simName)
        log_main_prog_masses = log10(
            mergers['WhenMergerMainProgMaxPastMass'] * (1e10 / cosmo.h))
        cond = log_main_prog_masses > minLogMainProgMaxPastMass  # log Msun
        for key in list(mergers.keys()):
            mergers[key] = mergers[key][cond]
        # the particle type belongs in the name of every mass column
        partName = partType.capitalize()
        named = {}
        for key, value in mergers.items():
            key = key.replace('MaxPastMass', f'MaxPast{partName}Mass')
            named[key.replace('TmaxMass', f'Tmax{partName}Mass')] = value
        mergers = named
        # root descendant
        count = len(mergers['WhenMergerMainProgSnapNum'])
        tree_mdb = self.getTree('sublink_mdb')
        rootIndex = np.argmax(tree_mdb['SnapNum'])
        mergers['RootDescendantSnapNum'] = np.full(
            count, tree_mdb['SnapNum'][rootIndex], dtype=int)
        mergers['RootDescendantSubfindID'] = np.full(
            count, tree_mdb['SubfindID'][rootIndex], dtype=int)
        return dict(sorted(mergers.items()))

    def getMergerHistory(
            self, partType='stars', massType='SubhaloMassType',
            massRatioRange=(0.1, 1.),
            minLogMainProgMaxPastMass=8., definition='tmax'):
        """ Get the mergers along the main progenitor branch of this subhalo
        whose mass ratio falls in massRatioRange, as the dict of arrays that
        getBasicMergerHistory() returns.
        (definition picks the measure of the ratio, and names the prefix of
        the column it reads: 'maxPast' compares each progenitor's own maximum
        past mass, as il.sublink.numMergers() does, while 'tmax' compares
        both masses at t_max, the snapshot where the next progenitor reaches
        its maximum, following Rodriguez-Gomez et al. (2015). A merger whose
        main progenitor does not reach back to t_max has no ratio under
        'tmax', and drops out.)
        """
        if definition not in _MASS_RATIO_DEFINITIONS:
            raise ValueError(
                'definition must be one of '
                f'{_MASS_RATIO_DEFINITIONS}, not {definition!r}')
        if not (isinstance(massRatioRange, (list, tuple))
                and len(massRatioRange) == 2):
            raise ValueError(
                'massRatioRange must hold two values, not '
                f'{massRatioRange!r}')
        minMassRatio, maxMassRatio = (float(x) for x in massRatioRange)
        if not 0. <= minMassRatio < maxMassRatio <= 1.:
            raise ValueError(
                'massRatioRange must satisfy '
                f'0 <= lower < upper <= 1, not {massRatioRange!r}')
        mergers = self.getBasicMergerHistory(
            partType, massType, minLogMainProgMaxPastMass)
        # the definition names the prefix of the ratio column
        prefix = definition[:1].upper() + definition[1:]
        ratio = mergers[
            f'WhenMerger{prefix}{partType.capitalize()}MassRatio']
        cond = (ratio >= minMassRatio) & (ratio <= maxMassRatio)
        return {key: value[cond] for key, value in mergers.items()}

    # collisionless dynamics

    def _getOuterRadiusInCkpc(self, within_ckpch):
        """Turn a number or a named radius into the outer radius [ckpc/h]."""
        if isinstance(within_ckpch, (int, float, np.integer, np.floating)):
            return float(within_ckpch)
        if isinstance(within_ckpch, str) and within_ckpch in _NAMED_RADII:
            # the same names and bases that getParts() resolves
            return float(_processingWithinCkpch(
                within_ckpch, self.fofinfo['Group_R_Crit200'],
                self.info['SubhaloHalfmassRadType'][
                    il.util.partTypeNum('stars')])[1])
        raise TypeError(
            "'within_ckpch' must be a number or one of "
            f'{list(_NAMED_RADII)}, not {within_ckpch!r}')

    def getTwoBodyScatteringRelativeSquareVelocityChange(
            self, within_ckpch, component='dm', gravity='Newton'):
        """ Get the relative square velocity change after crossing the system.
        See Binney & Tremaine's book and Ludlow et al. 2019 (a,b) for
        details; within_ckpch is a number or a named radius.
        """
        def get_particle_mass_ratio():
            # mu = m_dm/m_gas, the same for every particle of a simulation
            cosmo = getSimCosmology(self.simName)
            mu = cosmo.Odm0 / cosmo.Ob0
            return mu

        def get_particles_mass_ratio(within_ckpch):
            # psi = M_stars/M_dm, which grows towards the centre
            dm_mass = self.getPartsMass(
                partType='dm', within_ckpch=within_ckpch)
            stars_mass = self.getPartsMass(
                partType='stars', onlyRealStars=True,
                within_ckpch=within_ckpch)
            psi = stars_mass / dm_mass
            return psi

        if component not in ('dm', 'dm and stars'):
            raise ValueError(
                "component must be 'dm' or 'dm and stars', not "
                f'{component!r}')
        if gravity not in ('Newton', 'Plummer'):
            raise ValueError(
                f"gravity must be 'Newton' or 'Plummer', not {gravity!r}")
        within_ckpch = self._getOuterRadiusInCkpc(within_ckpch)
        dm_num = self.getParts(
            partType='dm', within_ckpch=within_ckpch)['count']
        if dm_num <= 1:
            return np.nan
        if component == 'dm':
            left = 8. / dm_num
            # bmax=R, bmin=b90, Lambda=bmax/bmin
            Lambda = dm_num
        else:
            mu = get_particle_mass_ratio()
            psi = get_particles_mass_ratio(within_ckpch)
            left = (8. / dm_num) * (1. + psi / mu) / (1. + psi)**2.
            Lambda = dm_num * (1. + psi) / (1. + (1. / mu))
        if gravity == 'Newton':
            right = np.log(Lambda)
        else:
            # bmax=R, bmin=softening/sqrt2
            cosmo = getSimCosmology(self.simName)
            header = getSnapHeader(self.simName, self.snapnum)
            softening = getSnapPhySoftening(
                self.simName, self.snapnum)  # kpc
            softening = softening / (header['Time'] / cosmo.h)  # ckpc/h
            bmin = softening / np.sqrt(2.)
            bmax = within_ckpch

            def func(b, softening):
                b2 = np.power(b, 2.)
                s2 = np.power(softening, 2)
                return (np.log(b2 + s2) + (s2 / (b2 + s2))) / 2.

            # a radius below the softening leaves no range to integrate over
            right = func(bmax, softening) - func(bmin, softening) \
                if bmax > bmin else np.nan
        return left * right

    def getTwoBodyScatteringScaledRelaxTime(
            self, within_ckpch, component='dm', gravity='Newton'):
        """ Get the relaxation time.
        (In units of the t200, roughly the Hubble time; within_ckpch is a
        number or a named radius.)
        """
        def get_mean_rho_ratio(within_ckpch):
            cosmo = getSimCosmology(self.simName)
            header = getSnapHeader(self.simName, self.snapnum)
            M_enclosed = (self.getAllPartsMass(within_ckpch=within_ckpch)
                          * (1e10 * units.Msun / cosmo.h))  # Msun
            R = within_ckpch * (header['Time'] * units.kpc / cosmo.h)  # kpc
            mean_rho = M_enclosed / ((4. / 3.) * np.pi * (R**3))
            crit_rho = cosmo.critical_density(header['Redshift'])
            mean_rho_ratio = mean_rho / crit_rho
            mean_rho_ratio = mean_rho_ratio.to(
                units.dimensionless_unscaled).value
            # a non-positive or undefined density ratio has no relax time
            if not (mean_rho_ratio > 0.):
                mean_rho_ratio = np.nan
            return mean_rho_ratio

        within_ckpch = self._getOuterRadiusInCkpc(within_ckpch)
        re_square_vel_change \
            = self.getTwoBodyScatteringRelativeSquareVelocityChange(
                within_ckpch=within_ckpch,
                component=component, gravity=gravity)
        mean_rho_ratio = get_mean_rho_ratio(within_ckpch)
        kappa_relax = (np.sqrt(200.) * mean_rho_ratio**(-1. / 2.)
                       / re_square_vel_change)
        return kappa_relax

    def getConvergenceRadius(self, component='dm', gravity='Newton'):
        """ Get the 'convergence radius' [ckpc/h] corresponding to
        scaled relaxation time = 1. """
        def func(xs):
            # the root of func is the radius where the scaled relaxation
            # time is 1
            xs = np.atleast_1d(np.asarray(xs, dtype=float))
            ys = [self.getTwoBodyScatteringScaledRelaxTime(
                      within_ckpch=x,
                      component=component,
                      gravity=gravity)
                  for x in xs]
            return np.array(ys, dtype=float) - 1.

        sol = optimize.root(func, np.pi)
        if not sol.success:
            return np.nan
        positive = sol.x > 0.
        if not np.any(positive):
            return np.nan
        root = sol.x[positive][np.argmin(np.abs(sol.fun[positive]))]
        # the solver can stop where the relaxation time never reaches 1
        if not np.all(np.isclose(func(root), 0., rtol=0., atol=1e-3)):
            return np.nan
        return root

    def getPartsSpuriousCollisionalHeatingTime(self, partType,
                                               alpha, beta, ki_lnLambda,
                                               **kwargs):
        """ Get the spurious collisional heating time-scale
        from the empirical model of Ludlow et al. (2021).
        https://academic.oup.com/mnras/article/508/4/5114/6380507

        The model is their equation 8: the time for the stellar velocity
        dispersion to grow to that of the dark matter,

            t_heat = t_c / [sqrt(2) pi ki_lnLambda
                            (rho_dm / rho_200)^alpha
                            (sigma_dm / V_200)^(-beta)],

        with t_c = (G^2 rho_dm m_dm / sigma_dm^3)^(-1) from their equation 5.
        alpha, beta and ki_lnLambda are the three free parameters that they
        calibrate in their section 4.2, and sigma_dm is the one-dimensional
        velocity dispersion of the dark matter, so the 3D SubfindVelDisp is
        divided by sqrt(3).
        """
        # basic
        cosmo = getSimCosmology(self.simName)
        header = getSnapHeader(self.simName, self.snapnum)
        fields = ['SubfindDMDensity', 'SubfindVelDisp']
        parts = self.getParts(partType=partType, fields=fields, **kwargs)
        # spurious collisional heating time-scale
        parts['CollisionalHeatingTime'] = np.full(
            parts['count'], np.nan, dtype=float)
        if parts['count'] > 0:
            mass_dm = (self.getSimMeta()['mass_dm']
                       * (1e10 * units.Msun / cosmo.h))
            rho_dm = (parts['SubfindDMDensity']
                      * (1e10 * units.Msun / cosmo.h)
                      / (header['Time'] * units.kpc / cosmo.h)**3)
            vel_disp_dm = (parts['SubfindVelDisp'] * np.sqrt(1. / 3.)
                           * (units.km / units.s))  # 1D velocity dispersion
            rho_200 = cosmo.critical_density(header['Redshift']) * 200.
            M_200 = (self.fofinfo['Group_M_Crit200']
                     * (1e10 * units.Msun / cosmo.h))
            R_200 = (self.fofinfo['Group_R_Crit200']
                     * (header['Time'] * units.kpc / cosmo.h))
            G = const.G  # pyright: ignore  (astropy carries no stub)
            V_200 = np.sqrt(G * M_200 / R_200)
            # Eq.8, Ludlow et al. (2021)
            left = ((G**2.) * rho_dm * mass_dm / (vel_disp_dm**3.))**-1.
            left = left.decompose()  # t_c
            right = (np.sqrt(2.) * np.pi * ki_lnLambda
                     * (rho_dm / rho_200)**alpha
                     * (vel_disp_dm / V_200)**(-beta))**-1.
            t_heat = left * right
            t_heat = t_heat.decompose()
            t_heat = t_heat.to(units.Gyr)  # Gyr
            parts['CollisionalHeatingTime'] = t_heat.value
        return parts

    # supplementary data catalogs

    def getStellarCirc(self):
        """ Get the stellar circularities of this subhalo into self.circ.
        https://www.tng-project.org/data/docs/specifications/#sec5c
        """
        self.circ = getSubhaloStellarCirc(
            self.simName, self.snapnum, self.sfid)

    def getStellarAssembly(self):
        """ Get the stellar assembly of this subhalo into
        self.stellar_assembly.
        https://www.tng-project.org/data/docs/specifications/#sec5g
        """
        self.stellar_assembly = getSubhaloStellarAssembly(
            self.simName, self.snapnum, self.sfid)

    def getStructuralProperties(self, warning=False):
        """ Get the structural properties of the host FoF halo into
        self.structural_properties, computed from the dark matter particles
        of the central subhalo within R200c.
        https://www.tng-project.org/data/docs/specifications/#sec5q
        """
        if self.isCentral():
            halo = self.getFoFHaloInstance()
            halo.getStructuralProperties()
            self.structural_properties = halo.structural_properties
        else:
            if warning:
                warnings.warn(
                    f'[{self.simName} {self.snapnum:d} {self.sfid:d}] is not '
                    'the central subhalo of its host FoF halo, so it has no '
                    'structural properties.', stacklevel=2)
            self.structural_properties = {}
