"""
Runnable checks of ztng.classes.merger.

Usage:
    python tests/test_merger.py
    pytest tests/test_merger.py

Every check works on synthetic merger trees and on particles held in memory,
so it needs neither data files nor a network. A fake subhalo serves the trees
and the catalog entries, and the four readers that merger calls at module
level are replaced for the whole file, as every check wants the same ones.
"""

import os
import sys
from copy import deepcopy

import numpy as np
from astropy import units
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ztng.classes import merger as mergerModule  # noqa: E402
from ztng.classes.merger import (  # noqa: E402
    Merger,
    _foldMassRatio,
    _getOrbitalAngularMomentum,
    prune,
)
from ztng.classes.subhalo import Subhalo  # noqa: E402

# the angular momentum that every method of the class returns
_AM = units.Msun * units.kpc * units.km / units.s

# the synthetic snapshots run from 12 down to 9; the lookback time counts
# back from 100 Gyr, and the scale factor of every snapshot is 0.5
_SCALE_FACTOR = 0.5
_HUBBLE = 0.7

# The main progenitor sits at the origin and does not move. The next one moves
# along the three relative positions below, newest snapshot first as SubLink
# returns a branch, so the pruned rows come out as (1, 0, 0), (0, 1, 0) and
# the diagonal.
_MAIN_TREE = {
    'SnapNum': np.array([12, 11, 10]),
    'SubfindID': np.array([1, 1, 1]),
    'SubhaloPos': np.zeros((3, 3)),
    'SubhaloVel': np.zeros((3, 3)),
}
_NEXT_TREE = {
    'SnapNum': np.array([12, 11, 10]),
    'SubfindID': np.array([2, 2, 2]),
    'SubhaloPos': np.array([[1., 1., 0.],
                            [0., 1., 0.],
                            [1., 0., 0.]]),
    'SubhaloVel': np.array([[1., 1., 0.],
                            [1., 1., 0.],
                            [1., 1., 0.]]),
}
# the branch of the root descendant, which holds one snapshot more on either
# side of the window centred on snapshot 11
_ROOT_TREE = {
    'SnapNum': np.array([13, 12, 11, 10, 9]),
    'SubfindID': np.array([5, 6, 7, 8, 9]),
    'SubhaloPos': np.zeros((5, 3)),
    'SubhaloVel': np.zeros((5, 3)),
}
# a next progenitor that only exists long after the window, so the two
# branches share no snapshot at all
_FAR_TREE = {
    'SnapNum': np.array([14, 13]),
    'SubfindID': np.array([2, 2]),
    'SubhaloPos': np.zeros((2, 3)),
    'SubhaloVel': np.zeros((2, 3)),
}


def lookback(snapnum):
    """The lookback time [Gyr] of a synthetic snapshot."""
    return 100. - np.asarray(snapnum)


class fakeSubhaloes:
    """The snapshots of the synthetic trees, as prune() reads them."""

    def __init__(self, simName, snapnums, sfids, parallel=True):
        self.snapnums = np.asarray(snapnums)

    def getRedshift(self):
        return np.full(len(self.snapnums), 1. / _SCALE_FACTOR - 1.)

    def getLookbackTime(self):
        return lookback(self.snapnums)


class fakeSubhalo(Subhalo):
    """A subhalo that serves the synthetic trees and particles from memory."""

    def __init__(self, simName='fake', snapnum=11, sfid=1):
        super().__init__(simName, snapnum, sfid)

    def getInfo(self):
        # the next progenitor starts at (1, 0, 0) with a diagonal velocity,
        # and the main one at the origin, which is what the initial pair of
        # the checks below needs
        info = {'SubhaloPos': np.zeros(3), 'SubhaloVel': np.zeros(3),
                'SubhaloMass': 10., 'SubhaloSpin': np.array([0., 0., 1.])}
        if self.sfid == 2:
            info['SubhaloPos'] = np.array([1., 0., 0.])
            info['SubhaloVel'] = np.array([1., 1., 0.])
            info['SubhaloMass'] = 5.
            info['SubhaloSpin'] = np.array([0., 0., 2.])
        return info

    def getHeader(self):
        return {'Time': _SCALE_FACTOR}

    def getCosmology(self):
        return FlatLambdaCDM(H0=100. * _HUBBLE, Om0=0.3)

    def getSimMeta(self):
        return {'boxsize': 1000.}

    def getLookbackTime(self):
        return lookback(self.snapnum)

    def getTree(self, treeType):
        if self.sfid == 1:
            return deepcopy(_MAIN_TREE)
        if self.sfid == 2:
            return deepcopy(_NEXT_TREE)
        if self.sfid == 3:
            return deepcopy(_FAR_TREE)
        return deepcopy(_ROOT_TREE)

    def getParts(self, partType, **kwargs):
        if partType == 'Gas':
            return {'count': 0}
        return {'count': 2,
                'Masses': np.array([1e-4, 2e-4]),
                'Coordinates': np.array([[1., 0., 0.], [0., 1., 0.]]),
                'Velocities': np.array([[0., 0., 10.], [0., 0., 10.]])}


# every check wants the same replacement, so it happens once
mergerModule.Subhalo = fakeSubhalo
mergerModule.Subhaloes = fakeSubhaloes
mergerModule.getSimMeta = lambda simName: {'boxsize': 1000.}
mergerModule.getSimCosmology = lambda simName: FlatLambdaCDM(
    H0=100. * _HUBBLE, Om0=0.3)


def a_merger(**kwargs):
    """A merger of the two synthetic progenitors at snapshot 11."""
    arguments = {'simName': 'fake', 'snapnum': 13, 'sfid': 6,
                 'main_prog_snapnum': 11, 'main_prog_sfid': 1,
                 'next_prog_snapnum': 11, 'next_prog_sfid': 2,
                 'time_window': 1.}
    arguments.update(kwargs)
    return Merger(**arguments)


def test_the_mass_ratio_folds_to_the_lighter_side():
    """The ratio does not depend on which member is called the main one."""
    assert _foldMassRatio(1., 4.) == 0.25
    assert _foldMassRatio(4., 1.) == 0.25
    assert _foldMassRatio(3., 3.) == 1.


def test_a_missing_mass_leaves_a_ratio_of_zero():
    """A next progenitor of zero mass merges away, and vice versa."""
    assert _foldMassRatio(0., 2.) == 0.
    assert _foldMassRatio(2., 0.) == 0.
    assert np.isnan(_foldMassRatio(0., 0.))


def test_prune_cuts_the_rows_of_the_window():
    """Only the snapshots inside the window survive, with their row order."""
    tree = {'SnapNum': np.array([12, 11, 10, 9]),
            'SubfindID': np.array([6, 7, 8, 9]),
            'SubhaloPos': np.zeros((4, 3)),
            'count': 4,
            'label': 'a scalar and a string are not rows'}
    kept = prune('fake', tree, [88., 90.])
    assert kept['SnapNum'].tolist() == [12, 11, 10]
    assert kept['SubfindID'].tolist() == [6, 7, 8]
    assert kept['SubhaloPos'].shape == (3, 3)
    assert 'count' not in kept and 'label' not in kept


def test_the_branches_of_a_merger_are_aligned_and_windowed():
    """The two progenitors share three snapshots, the descendant one more."""
    merger = a_merger()
    assert merger.count == 3
    assert merger.aligned_snapnums.tolist() == [10, 11, 12]
    assert merger.main_prog_tree_mpb['SnapNum'].tolist() == [10, 11, 12]
    assert merger.tree_mpb['SnapNum'].tolist() == [12, 11, 10]
    # the rows run from the oldest shared snapshot to the latest one
    assert merger.ini_main_prog.snapnum == 10
    assert merger.ini_next_prog.snapnum == 10
    assert merger.end_main_prog.snapnum == 12
    assert merger.end_main_prog.sfid == 6


def test_branches_without_a_shared_snapshot_have_no_boundary_subhaloes():
    """A window that the next progenitor misses leaves the three at None."""
    merger = a_merger(next_prog_sfid=3, time_window=0.5)
    assert merger.count == 0
    assert merger.aligned_snapnums.size == 0
    assert merger.ini_main_prog is None
    assert merger.ini_next_prog is None
    assert merger.end_main_prog is None


def test_the_orbital_positions_are_physical_kpc():
    """The comoving positions and the box are scaled by a/h."""
    merger = a_merger()
    merger.getOrbitalPlane()
    expected = np.array([[1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    expected = expected * _SCALE_FACTOR / _HUBBLE
    assert merger.re_coor.unit == units.kpc
    assert np.allclose(merger.re_coor.to_value(units.kpc), expected)
    assert merger.re_vel.unit == units.km / units.s
    assert np.allclose(merger.re_vel.to_value(units.km / units.s),
                       [[1., 1., 0.]] * 3)
    assert np.allclose(merger.re_dist.to_value(units.kpc),
                       np.linalg.norm(expected, axis=1))
    assert np.allclose(merger.re_vel_norm.to_value(units.km / units.s),
                       np.sqrt(2.))


def test_the_plane_through_a_flat_orbit_is_recovered():
    """The three relative positions lie in the z = 0 plane."""
    merger = a_merger()
    merger.getOrbitalPlane()
    assert np.allclose(merger.plane_param, 0.)
    assert np.allclose(merger.plane_normal, [0., 0., -1.])
    assert np.isclose(np.linalg.norm(merger.plane_normal), 1.)


def test_the_collision_angles_are_acute_and_start_at_the_oldest_row():
    """The pair flies at 45, 45 and 0 degrees to the line joining them."""
    merger = a_merger()
    merger.getCollisionAngle()
    # the diagonal row is parallel to itself up to the rounding of a/h
    assert np.allclose(merger.collision_angle, [45., 45., 0.],
                       atol=1e-5)
    assert np.isclose(merger.mean_collision_angle, 30.)
    assert np.isclose(merger.ini_collision_angle, 45.)
    assert not hasattr(merger, 'mean_sin_collision_angle')


def test_a_short_branch_has_no_plane():
    """Two rows do not fix a plane, so the plane stays at NaN."""
    merger = Merger('fake', 13, 6, 11, 1, 11, 2, time_window=0.5)
    assert merger.count == 1
    merger.getOrbitalPlane()
    assert np.all(np.isnan(merger.plane_param))
    assert np.all(np.isnan(merger.plane_normal))
    merger.getCollisionAngle()
    assert merger.collision_angle.shape == (1,)


def test_the_orbital_angular_momentum_of_the_initial_pair():
    """The orbit is weighted by the mass of the next progenitor."""
    merger = a_merger()
    next_prog_mass = 5. * 1e10 / _HUBBLE * units.Msun
    orbital = _getOrbitalAngularMomentum(
        merger.ini_main_prog, merger.ini_next_prog, next_prog_mass)
    expected = (next_prog_mass * (_SCALE_FACTOR / _HUBBLE)
                * np.array([0., 0., 1.]) * units.kpc * units.km / units.s)
    assert orbital.unit == _AM
    assert np.allclose(orbital.to_value(_AM), expected.to_value(_AM))


def test_the_external_angular_momentum_is_a_sum_of_projections():
    """Each term is the projection of one vector onto the main spin."""
    merger = a_merger()
    got = merger.getInitialExternalAngularMomentum()
    external, e_next, e_orbit, norm = got
    for value in (external, e_next, e_orbit, norm):
        assert value.unit == _AM
    mass_main = 10. * 1e10 / _HUBBLE
    spin = mass_main / _HUBBLE * np.array([0., 0., 1.])
    mass_next = 5. * 1e10 / _HUBBLE
    next_spin = mass_next * 2. / _HUBBLE * np.array([0., 0., 1.])
    orbit = mass_next * (_SCALE_FACTOR / _HUBBLE) * np.array([0., 0., 1.])
    assert np.isclose(norm.to_value(_AM), np.linalg.norm(spin))
    assert np.isclose(e_next.to_value(_AM), np.dot(spin, next_spin)
                      / np.linalg.norm(spin))
    assert np.isclose(e_orbit.to_value(_AM), np.dot(spin, orbit)
                      / np.linalg.norm(spin))
    assert np.isclose(external.to_value(_AM),
                      e_next.to_value(_AM) + e_orbit.to_value(_AM))


def test_the_components_of_the_external_angular_momentum():
    """Stars and baryons come from the particles, the total from the
    catalog."""
    merger = a_merger()
    for component in ('all', 'stars', 'baryon'):
        values = merger.getInitialExternalAngularMomentum(component)
        assert len(values) == 4
        for value in values:
            assert value.unit == _AM
            assert np.all(np.isfinite(value.to_value(_AM)))
    # the next progenitor holds no gas, so its baryons are its stars
    stars = merger.getInitialExternalAngularMomentum('stars')
    baryon = merger.getInitialExternalAngularMomentum('baryon')
    assert np.allclose(np.array([stars[0].to_value(_AM),
                                 stars[1].to_value(_AM),
                                 stars[2].to_value(_AM),
                                 stars[3].to_value(_AM)]),
                       np.array([baryon[0].to_value(_AM),
                                 baryon[1].to_value(_AM),
                                 baryon[2].to_value(_AM),
                                 baryon[3].to_value(_AM)]))


def test_an_unknown_component_is_an_error():
    """A set of particles the code does not know reaches the caller at once."""
    merger = a_merger()
    try:
        merger.getInitialExternalAngularMomentum('gas')
    except ValueError as err:
        assert 'stars' in str(err) and 'gas' in str(err)
    else:
        raise AssertionError('an unknown component did not raise')


def test_an_empty_window_has_no_external_angular_momentum():
    """No shared snapshot means NaN, in the unit of the method."""
    merger = a_merger(next_prog_sfid=3, time_window=0.5)
    values = merger.getInitialExternalAngularMomentum()
    assert len(values) == 4
    for value in values:
        assert value.unit == _AM
        assert np.all(np.isnan(value.to_value(_AM)))


if __name__ == '__main__':
    checks = [obj for name, obj in sorted(globals().items())
              if name.startswith('test_') and callable(obj)]
    for check in checks:
        check()
        print(f'PASS {check.__name__}')
    print(f'{len(checks)} checks passed')
