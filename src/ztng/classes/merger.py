"""
Process the data of a pair of merging galaxies in IllustrisTNG.
"""


from types import SimpleNamespace
from functools import cached_property
import numpy as np
from astropy import units
from ..tools import divide
from ..tools import getAngleBetween
from ..tools import leastSquarePlaneFitting
from ..tools import processingPbcRelativeCoord
from ..accessdata.online import getSimMeta
from ..accessdata.online import getSimCosmology
from .subhalo import Subhalo
from .subhalo import _getBranchInTree
from .subhalo import _MASS_RATIO_DEFINITIONS
from .subhaloes import Subhaloes

# the components that getInitialExternalAngularMomentum() knows
_EXTERNAL_ANGULAR_MOMENTUM_COMPONENTS = ('all', 'stars', 'baryon')
# the unit of every angular momentum that the merger methods return
_ANGULAR_MOMENTUM_UNIT = units.Msun * units.kpc * units.km / units.s


def prune(simName, tree, lbtime_window):
    """Cut a tree down to the snapshots inside a lookback-time window."""
    tp = Subhaloes(simName, tree['SnapNum'], tree['SubfindID'], parallel=False)
    tree['Redshift'] = tp.getRedshift()
    tree['LookbackTime'] = tp.getLookbackTime()
    tree['ScaleFactor'] = 1. / (1. + tree['Redshift'])
    cond = ((tree['LookbackTime'] <= np.max(lbtime_window))
            & (tree['LookbackTime'] >= np.min(lbtime_window)))
    for key, value in list(tree.items()):
        value = np.asarray(value)
        if value.ndim and len(value) == len(cond):
            tree[key] = value[cond]
        else:
            del tree[key]
    return tree


def _foldMassRatio(next_mass, main_mass):
    """The smaller mass over the larger one, so the ratio lies in [0, 1]."""
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.divide(next_mass, main_mass)
        return np.minimum(ratio, np.divide(1., ratio))


def _getPartsAngularMomentum(subhalo, **kwargs):
    """Return the total angular momentum and mass of a particle selection,
    both in physical units."""
    parts = subhalo.getParts(**kwargs)
    if parts['count'] > 0:
        particles = subhalo.getPartsInstance(parts, with_physical_units=True)
        L = particles.getAngularMomentum(specific=False, stack=True)
        mass = np.sum(particles.masses)
    else:
        L = np.full(3, 0., dtype=float) * _ANGULAR_MOMENTUM_UNIT
        mass = 0. * units.Msun
    return L, mass


def _checkAngularMomentumComponent(component):
    """Raise ValueError unless component names a known set of particles."""
    if component not in _EXTERNAL_ANGULAR_MOMENTUM_COMPONENTS:
        raise ValueError(
            'component must be one of '
            f'{_EXTERNAL_ANGULAR_MOMENTUM_COMPONENTS}, not {component!r}')


def _getOrbitalAngularMomentum(main_prog, next_prog, next_prog_mass):
    """Return the orbital angular momentum of a pair of subhaloes, in
    physical units."""
    scale_factor = main_prog.header['Time']
    re_coor = (np.array(next_prog.info['SubhaloPos'])
               - np.array(main_prog.info['SubhaloPos'])) \
        * (scale_factor * units.kpc / main_prog.cosmology.h)
    re_vel = (np.array(next_prog.info['SubhaloVel'])
              - np.array(main_prog.info['SubhaloVel'])) \
        * (units.km / units.s)
    return next_prog_mass * np.cross(re_coor, re_vel)


class Merger:

    def __init__(
            self, simName, snapnum, sfid, main_prog_snapnum, main_prog_sfid,
            next_prog_snapnum, next_prog_sfid, time_window=1.):
        self.simName = simName
        self.root_desc_snapnum = snapnum
        self.root_desc_sfid = sfid
        self.main_prog_snapnum = main_prog_snapnum
        self.main_prog_sfid = main_prog_sfid
        self.next_prog_snapnum = next_prog_snapnum
        self.next_prog_sfid = next_prog_sfid
        self.time_window = time_window

    # basic properties

    @cached_property
    def root_desc(self):
        """The descendant at the end of the branch."""
        return Subhalo(self.simName, self.root_desc_snapnum,
                       self.root_desc_sfid)

    @cached_property
    def main_prog(self):
        """The main progenitor of this merger."""
        return Subhalo(self.simName, self.main_prog_snapnum,
                       self.main_prog_sfid)

    @cached_property
    def next_prog(self):
        """The other progenitor of this merger."""
        return Subhalo(self.simName, self.next_prog_snapnum,
                       self.next_prog_sfid)

    @property
    def lbtime_window(self):
        """Both ends of the lookback-time window [Gyr] around the main
        progenitor."""
        lbtime = self.main_prog.lookbacktime
        return np.array([lbtime - self.time_window,
                         lbtime + self.time_window])

    # mass ratio

    def _getProgenitorBranches(self, partType, massType):
        """Return the mass growth histories of the main and next progenitors of
        this merger, as masses and snapnums."""
        # read the branches whole, not from self.pruned: both definitions
        # can need a snapshot outside the window, where t_max for the next
        # progenitor peaks or where the main progenitor peaks
        main_masses, main_snapnums = _getBranchInTree(
            self.main_prog.getTree('sublink_mpb'), 0, partType, massType)
        next_masses, next_snapnums = _getBranchInTree(
            self.next_prog.getTree('sublink_mpb'), 0, partType, massType)
        return main_masses, main_snapnums, next_masses, next_snapnums

    def getMaxPastMassRatio(
            self, partType='stars', massType='SubhaloMassType'):
        """Get the mass ratio of this merger from the maximum past masses,
        the measure that il.sublink.numMergers() counts by."""
        main_masses, _, next_masses, _ = self._getProgenitorBranches(
            partType, massType)
        self.max_past_mass_ratio = _foldMassRatio(
            np.max(next_masses), np.max(main_masses))
        return self.max_past_mass_ratio

    def getTmaxMassRatio(
            self, partType='stars', massType='SubhaloMassType'):
        """Get the mass ratio of this merger at t_max, the snapshot where the
        next progenitor peaks, following Rodriguez-Gomez et al. (2015)."""
        main_masses, main_snapnums, next_masses, next_snapnums = (
            self._getProgenitorBranches(partType, massType))
        peak = int(np.argmax(next_masses))
        atTmax = main_masses[main_snapnums == next_snapnums[peak]]
        main_mass = float(atTmax[0]) if atTmax.size else np.nan
        self.tmax_mass_ratio = _foldMassRatio(next_masses[peak], main_mass)
        return self.tmax_mass_ratio

    def getMassRatio(
            self, partType='stars', massType='SubhaloMassType',
            definition='tmax'):
        """Get the mass ratio of this merger, by either definition."""
        if definition not in _MASS_RATIO_DEFINITIONS:
            raise ValueError(
                'definition must be one of '
                f'{_MASS_RATIO_DEFINITIONS}, not {definition!r}')
        getter = (self.getMaxPastMassRatio if definition == 'maxPast'
                  else self.getTmaxMassRatio)
        self.mass_ratio = getter(partType, massType)
        return self.mass_ratio

    # pruned branches

    @cached_property
    def pruned(self):
        """The main progenitor branches cut to the lookback-time window and
        aligned on their shared snapshots."""
        tree_mpb = prune(self.simName, self.root_desc.getTree('sublink_mpb'),
                         self.lbtime_window)
        main_prog_tree_mpb = prune(
            self.simName, self.main_prog.getTree('sublink_mpb'),
            self.lbtime_window)
        next_prog_tree_mpb = prune(
            self.simName, self.next_prog.getTree('sublink_mpb'),
            self.lbtime_window)
        # the snapshots both progenitors share, in ascending order
        aligned_snapnums, comm1, comm2 = np.intersect1d(
            main_prog_tree_mpb['SnapNum'], next_prog_tree_mpb['SnapNum'],
            return_indices=True)
        # np.intersect1d sorts its output, so scatter the rows back by index
        main_prog_tree_mpb = {key: value[comm1]
                              for key, value in main_prog_tree_mpb.items()}
        next_prog_tree_mpb = {key: value[comm2]
                              for key, value in next_prog_tree_mpb.items()}
        # count is how many snapshots the two progenitors share.
        count = len(aligned_snapnums)
        # None while there is no shared snapshot
        ini_main_prog = ini_next_prog = end_main_prog = None
        if count:
            # the aligned rows run from the oldest to the latest snapshot
            ini_main_prog = Subhalo(self.simName,
                                    main_prog_tree_mpb['SnapNum'][0],
                                    main_prog_tree_mpb['SubfindID'][0])
            ini_next_prog = Subhalo(self.simName,
                                    next_prog_tree_mpb['SnapNum'][0],
                                    next_prog_tree_mpb['SubfindID'][0])
            # the window is centred on the merger snapshot, so the branch
            # of the descendant holds at least that row
            latest = int(np.argmax(tree_mpb['SnapNum']))
            end_main_prog = Subhalo(self.simName, tree_mpb['SnapNum'][latest],
                                    tree_mpb['SubfindID'][latest])
        return SimpleNamespace(
            count=count, aligned_snapnums=aligned_snapnums,
            tree_mpb=tree_mpb, main_prog_tree_mpb=main_prog_tree_mpb,
            next_prog_tree_mpb=next_prog_tree_mpb,
            ini_main_prog=ini_main_prog, ini_next_prog=ini_next_prog,
            end_main_prog=end_main_prog)

    @property
    def count(self):
        """The number of snapshots the two progenitors share.
        (See pruned.)"""
        return self.pruned.count

    @property
    def aligned_snapnums(self):
        """The shared snapshots, in ascending order. (See pruned.)"""
        return self.pruned.aligned_snapnums

    @property
    def tree_mpb(self):
        """The pruned branch of the root descendant. (See pruned.)"""
        return self.pruned.tree_mpb

    @property
    def main_prog_tree_mpb(self):
        """The pruned branch of the main progenitor. (See pruned.)"""
        return self.pruned.main_prog_tree_mpb

    @property
    def next_prog_tree_mpb(self):
        """The pruned branch of the next progenitor. (See pruned.)"""
        return self.pruned.next_prog_tree_mpb

    @property
    def ini_main_prog(self):
        """The main progenitor at the oldest shared snapshot.
        (See pruned.)"""
        return self.pruned.ini_main_prog

    @property
    def ini_next_prog(self):
        """The next progenitor at the oldest shared snapshot.
        (See pruned.)"""
        return self.pruned.ini_next_prog

    @property
    def end_main_prog(self):
        """The root descendant at the latest snapshot of the window.
        (See pruned.)"""
        return self.pruned.end_main_prog

    # orbital parameters

    def getOrbitalPlane(self):
        """Fit the orbital plane of this merger."""
        # the relative position, in ckpc/h
        re_coor = (self.next_prog_tree_mpb['SubhaloPos']
                   - self.main_prog_tree_mpb['SubhaloPos'])
        re_coor = processingPbcRelativeCoord(
            re_coor, getSimMeta(self.simName)['boxsize'])
        # in physical kpc, as the relative velocity is already in km/s
        scale_factor = self.main_prog_tree_mpb['ScaleFactor'][:, None]
        self.re_coor = (re_coor * scale_factor
                        / getSimCosmology(self.simName).h) * units.kpc
        self.re_vel = (self.next_prog_tree_mpb['SubhaloVel']
                       - self.main_prog_tree_mpb['SubhaloVel']) \
            * (units.km / units.s)
        self.re_dist = np.linalg.norm(self.re_coor, axis=1)
        self.re_vel_norm = np.linalg.norm(self.re_vel, axis=1)

        # orbital plane, in physical kpc as the distances above,
        # as using comoving path would tilt the plane
        if self.count >= 3:
            self.plane_param, self.plane_normal = leastSquarePlaneFitting(
                *self.re_coor.to_value(units.kpc).T)
        else:
            self.plane_param = np.full(3, np.nan, dtype=float)
            self.plane_normal = np.full(3, np.nan, dtype=float)

    def getCollisionAngle(self):
        """Get the collision angle during this merger process.
        (See Zeng et al. 2021 for details.)"""
        if self.count:
            self.getOrbitalPlane()
            collision_angle_arr = np.full(
                self.count, np.nan, dtype=float)  # [degree]
            for idx in range(self.count):
                angle = getAngleBetween(
                    self.re_coor[idx], self.re_vel[idx],
                    angle_unit='degree').value
                angle = np.min([angle, 180. - angle])  # acute angle
                collision_angle_arr[idx] = angle
            self.collision_angle = collision_angle_arr
            self.mean_collision_angle = np.nanmean(collision_angle_arr)
            self.ini_collision_angle = collision_angle_arr[0]
        else:
            self.collision_angle = np.array([], dtype=float)
            self.mean_collision_angle = np.nan
            self.ini_collision_angle = np.nan

    def _getComponentAngularMomentum(self, subhalo, component):
        """Return the total angular momentum and mass of one component of a
        subhalo, in physical units."""
        if component == 'all':
            # SubhaloSpin is a mass weighted specific angular momentum in
            # physical kpc/h, not comoving: no scale factor here
            h = getSimCosmology(self.simName).h
            mass = subhalo.info['SubhaloMass'] * (1e10 * units.Msun / h)
            L = (mass * subhalo.info['SubhaloSpin']
                 * (units.kpc / h) * (units.km / units.s))
            return L, mass
        L, mass = _getPartsAngularMomentum(
            subhalo, partType='Stars', onlyRealStars=True)
        if component == 'stars':
            return L, mass
        L_gas, mass_gas = _getPartsAngularMomentum(
            subhalo, partType='Gas', onlySFingGas=False)
        return L + L_gas, mass + mass_gas  # pyright: ignore

    def getInitialExternalAngularMomentum(self, component='all'):
        """Get the initial external angular momentum of this merger, in
        physical units. (See Martin et al. 2018 and Zeng et al. 2021.)"""
        _checkAngularMomentumComponent(component)
        if self.count:
            L_main, _ = self._getComponentAngularMomentum(
                self.ini_main_prog, component)
            L_next, next_prog_mass = self._getComponentAngularMomentum(
                self.ini_next_prog, component)
            L_orbit = _getOrbitalAngularMomentum(
                self.ini_main_prog, self.ini_next_prog, next_prog_mass)
        else:
            nan_ang_mom = np.full(3, np.nan, dtype=float) \
                * _ANGULAR_MOMENTUM_UNIT
            L_main = L_next = L_orbit = nan_ang_mom

        L_main_norm = np.linalg.norm(L_main)
        L_ext_next = divide(np.dot(L_main, L_next), L_main_norm)
        L_ext_orbit = divide(np.dot(L_main, L_orbit), L_main_norm)
        L_external = L_ext_next + L_ext_orbit
        return L_external, L_ext_next, L_ext_orbit, L_main_norm
