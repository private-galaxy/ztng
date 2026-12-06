"""
Runnable checks of ztng.classes.subhalo.

Usage:
    python tests/test_subhalo.py
    pytest tests/test_subhalo.py

Every check works on a synthetic merger tree and on particles held in memory,
so it needs neither data files nor a network. The fake subhalo replaces the
readers that would leave this machine; the three module level functions that
the code calls instead of methods are replaced where a check needs them.
"""

import os
import sys
import types

import numpy as np
import pytest
from astropy import units
from astropy import constants as const
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import illustris_python as il  # noqa: E402
from ztng.accessdata import auto  # noqa: E402
from ztng.classes import group as groupModule  # noqa: E402
from ztng.classes import groupdataaccess  # noqa: E402
from ztng.classes import subhalo as subhaloModule  # noqa: E402
from ztng.classes.subhalo import Subhalo  # noqa: E402

# A merger tree of six rows: the root at snapshot 3, its main branch down to
# snapshot 0 (rows 0-3), and one next progenitor at snapshot 2 with its own
# leaf (rows 4-5). SubhaloID is contiguous, as in SubLink.
_TREE = {
    'SubhaloID': np.array([10, 11, 12, 13, 14, 15]),
    'SnapNum': np.array([3, 2, 1, 0, 2, 1]),
    'SubfindID': np.array([0, 1, 2, 3, 4, 5]),
    'FirstProgenitorID': np.array([11, 12, 13, -1, 15, -1]),
    'NextProgenitorID': np.array([-1, 14, -1, -1, -1, -1]),
    'MainLeafProgenitorID': np.array([13, 13, 13, 13, 15, 15]),
    'GroupFirstSub': np.array([0, 1, 2, 0, 1, 4]),
    'SubhaloMassType': np.array([
        [0., 40., 0., 0., 100., 0.],
        [0., 10., 0., 0., 8., 0.],
        [0., 8., 0., 0., 6., 0.],
        [0., 6., 0., 0., 4., 0.],
        [0., 2., 0., 0., 2., 0.],
        [0., 1., 0., 0., 1., 0.],
    ]),
}

# The main branch alone, as the reader returns it for 'sublink_mpb'.
_MPB = {key: value[:4] for key, value in _TREE.items()}

# The main descendant branch of row 1, down to itself, as the reader returns
# it for 'sublink_mdb'.
_MDB = {key: value[:2] for key, value in _TREE.items()}

# A tree whose two sides peak at different snapshots: the main progenitor at
# snapshot 2 with 9, the next one at snapshot 1 with 6.
_PEAK_TREE = {
    'SubhaloID': np.array([10, 11, 12, 13, 14, 15]),
    'SnapNum': np.array([3, 2, 1, 0, 2, 1]),
    'SubfindID': np.array([0, 1, 2, 3, 4, 5]),
    'FirstProgenitorID': np.array([11, 12, 13, -1, 15, -1]),
    'NextProgenitorID': np.array([-1, 14, -1, -1, -1, -1]),
    'MainLeafProgenitorID': np.array([13, 13, 13, 13, 15, 15]),
    'SubhaloMassType': np.array([
        [0., 0., 0., 0., 5., 0.],
        [0., 0., 0., 0., 9., 0.],
        [0., 0., 0., 0., 2., 0.],
        [0., 0., 0., 0., 1., 0.],
        [0., 0., 0., 0., 4., 0.],
        [0., 0., 0., 0., 6., 0.],
    ]),
}

# A tree whose main progenitor appears at snapshot 5 while the next one peaks
# at snapshot 3, so there is no main-progenitor mass at t_max.
_LATE_TREE = {
    'SubhaloID': np.array([10, 11, 12, 13]),
    'SnapNum': np.array([6, 5, 5, 3]),
    'SubfindID': np.array([0, 1, 4, 5]),
    'FirstProgenitorID': np.array([11, -1, 13, -1]),
    'NextProgenitorID': np.array([-1, 12, -1, -1]),
    'MainLeafProgenitorID': np.array([11, 11, 13, 13]),
    'SubhaloMassType': np.array([
        [0., 0., 0., 0., 5., 0.],
        [0., 0., 0., 0., 7., 0.],
        [0., 0., 0., 0., 4., 0.],
        [0., 0., 0., 0., 9., 0.],
    ]),
}

# A branch of three rows, and the stars held by each row at that snapshot.
_BRANCH = {
    'SubhaloID': np.array([30, 20, 10]),
    'SnapNum': np.array([15, 14, 13]),
    'SubfindID': np.array([3, 2, 1]),
}
_BRANCH_STARS = {
    13: [101, 102],
    14: [101, 102, 103],
    15: [101, 102, 103, 104, 105],
}
# the lookback time when each star was born [Gyr], and where it sat at that
# snapshot [ckpc/h]: the fake snapshot table counts back from 100 Gyr, so
# these are snapshots 13, 12, 14, 14 and 15
_BIRTH_LBTIME = {101: 87., 102: 88., 103: 86., 104: 86., 105: 85.}
_COORD = {101: [0.7, 0., 0.], 102: [0., 0.7, 0.], 103: [1.4, 0., 0.],
          104: [9., 9., 9.], 105: [0., 2.1, 0.]}
_STARS = {
    'count': 5,
    'ParticleIDs': np.array([101, 102, 103, 104, 105]),
    'BirthLookbackTime': np.array([87., 88., 86., 86., 85.]),
}


_INFO = {
    'SubhaloGrNr': 0,
    'SubhaloPos': np.array([5., 5., 5.]),
    'SubhaloVel': np.array([1., 2., 3.]),
    'SubhaloMass': 8.,
    'SubhaloMassType': np.array([0., 4., 0., 0., 4., 0.]),
    'SubhaloHalfmassRadType': np.array([1., 1., 1., 1., 1.5, 1.]),
    'SubhaloLenType': np.array([0, 4, 0, 0, 3, 0]),
    'SubhaloVelDisp': 30.,
}

_HALO_INFO = {
    'GroupFirstSub': 0,
    'GroupLen': 8,
    'GroupPos': np.array([5., 5., 5.]),
    'Group_R_Crit200': 50.,
    'Group_M_Crit200': 100.,
}


class fakeSubhalo(Subhalo):
    """A subhalo that serves the synthetic tree and three stars from memory."""

    def __init__(self, simName='fake', snapnum=3, sfid=0):
        super().__init__(simName, snapnum, sfid)

    def getInfo(self):
        return dict(_INFO)

    def getFoFHaloInfo(self):
        return dict(_HALO_INFO)

    def getTree(self, treeType):
        if treeType == 'sublink_mpb':
            return _MPB
        if treeType == 'sublink_mdb':
            return _MDB
        return _TREE

    def getCosmology(self):
        return FlatLambdaCDM(H0=70., Om0=0.3)

    def getHeader(self):
        return {'Time': 1.0}

    def getRedshift(self):
        return 0.

    def getSimMeta(self):
        return {'mass_dm': 0.25, 'boxsize': 1000.}

    def getRealStars(self, **kwargs):
        return {key: np.copy(value) if isinstance(value, np.ndarray) else value
                for key, value in _STARS.items()}

    def getSnap(self, partType, fields):
        data = {
            'count': 3,
            'ParticleIDs': np.array([7, 5, 6]),
            'Masses': np.full(3, 0.25),
            'Coordinates': np.array([[5., 5., 5.],
                                     [5.5, 5., 5.],
                                     [5., 5.5, 5.]]),
            'Velocities': np.array([[0., 0., 0.],
                                    [1., 0., 0.],
                                    [0., 1., 0.]]),
        }
        return data


class fakeCosmology:
    """A cosmology whose lookback time is the redshift, in Gyr."""

    h = 0.7

    def lookback_time(self, redshift):
        return np.asanyarray(redshift) * units.Gyr


class fakeProgenitor(Subhalo):
    """A subhalo of the synthetic tree: an id, and the stars of its row."""

    def __init__(self, simName, snapnum, sfid):
        self.simName = simName
        self.snapnum = snapnum
        self.sfid = sfid
        self.center_position = np.zeros(3)
        self.header = {'Time': 1.}
        self.cosmology = fakeCosmology()

    def getTree(self, treeType):
        return _TREE

    def getSimMeta(self):
        return {'mass_dm': 0.25, 'boxsize': 1000.}

    def getParts(self, partType, **kwargs):
        ids = np.array(_BRANCH_STARS.get(self.snapnum, []), dtype=int)
        return {
            'count': int(ids.size),
            'ParticleIDs': ids,
            'Coordinates': np.array(
                [_COORD[i] for i in ids], dtype=float).reshape(-1, 3),
            'GFM_StellarFormationTime': np.array(
                [1. / (1. + _BIRTH_LBTIME[i]) for i in ids], dtype=float),
            # snapshot 13 is a full one, so the reader also asks for these
            'GFM_StellarPhotometrics': np.zeros((ids.size, 8)),
        }


# the three particles of the subhalo, which the fake halo holds in the
# order of its own ids, so that a positional match would permute them
_HALO_PARTS = {
    'count': 3,
    'ParticleIDs': np.array([5, 6, 7]),
    'Masses': np.full(3, 0.25),
    'Coordinates': np.array([[5.5, 5., 5.],
                             [5., 5.5, 5.],
                             [5., 5., 5.]]),
    'Velocities': np.zeros((3, 3)),
}


class fakeHalo:
    """A host halo that holds the particles of the subhalo in another order."""

    fofid = 0

    def __init__(self, subhalo):
        self.subhalo = subhalo

    def getAllParts(self, **kwargs):
        return {key: np.copy(value) if isinstance(value, np.ndarray) else value
                for key, value in _HALO_PARTS.items()}

    def getPartsInstance(self, parts, **kwargs):
        return self.subhalo.getPartsInstance(parts, **kwargs)


def patch(target, attribute, value):
    """Replace an attribute, and return the call that puts it back."""
    original = getattr(target, attribute)
    setattr(target, attribute, value)
    return lambda: setattr(target, attribute, original)


def test_an_unknown_circularity_definition_is_an_error():
    """A definition the code does not know reaches the caller at once."""
    try:
        fakeSubhalo().getPartsCircularities('stars', 'sales')
    except ValueError as err:
        assert 'abadi' in str(err) and 'scannapieco' in str(err)
    else:
        raise AssertionError('an unknown definition did not raise')


def test_the_index_of_the_subhalo_in_a_tree():
    """The index comes from the snapshot and the Subfind ID together."""
    subhalo = fakeSubhalo(snapnum=2, sfid=4)
    assert subhalo.getIndexInTree(_TREE) == 4
    assert fakeSubhalo(snapnum=3, sfid=0).getIndexInTree(_TREE) == 0


def test_an_index_outside_the_tree_is_an_error():
    """A subhalo that the tree does not hold raises, instead of indexing."""
    try:
        fakeSubhalo(snapnum=3, sfid=99).getIndexInTree(_TREE)
    except ValueError as err:
        assert 'not in the tree' in str(err)
    else:
        raise AssertionError('a subhalo outside the tree did not raise')


def test_the_progenitor_ids_of_a_snapshot():
    """The main branch gives one id, the full tree gives an array."""
    root = fakeSubhalo(snapnum=3, sfid=0)
    assert root.getProgenitorsID(1) == 2
    assert np.array_equal(root.getProgenitorsID(1, only_main=False),
                          np.array([2, 5]))
    assert root.getProgenitorsID(7) == -1
    assert root.getProgenitorsID(7, only_main=False).size == 0


def test_the_progenitor_and_the_descendant_next_to_a_subhalo():
    """The branches are ordered, so both neighbours are the rows beside."""
    root = fakeSubhalo(snapnum=3, sfid=0)
    assert root.getMainProgenitor() == (2, 1)
    assert root.getMainLeafProgenitor() == (0, 3)
    assert fakeSubhalo(snapnum=2, sfid=1).getDescendant() == (3, 0)


def test_a_branch_of_one_row_has_no_neighbour():
    """A subhalo alone on its branch gets the sentinel, not a neighbour."""
    alone = {'SnapNum': np.array([3]), 'SubfindID': np.array([0])}
    restore = patch(fakeSubhalo, 'getTree', lambda self, treeType: alone)
    try:
        subhalo = fakeSubhalo()
        assert subhalo.getMainProgenitor() == (-1, -1)
        assert subhalo.getDescendant() == (-1, -1)
        # a subhalo without a progenitor is its own leaf progenitor
        assert subhalo.getMainLeafProgenitor() == (3, 0)
    finally:
        restore()


def test_the_maximum_past_mass_of_a_branch():
    """The branch slice and the main branch give the same maximum."""
    root = fakeSubhalo(snapnum=3, sfid=0)
    in_tree = root.getMaxPastMass('stars', 'SubhaloMassType', inputTree=_TREE)
    in_mpb = root.getMaxPastMass('stars', 'SubhaloMassType')
    assert in_tree == 100.
    assert in_mpb == 100.
    progenitor = fakeSubhalo(snapnum=2, sfid=1)
    assert progenitor.getMaxPastMass('stars', 'SubhaloMassType',
                                     inputTree=_TREE) == 8.


def test_the_basic_merger_history_of_a_tree():
    """One merger in the tree, with the mass of both of its sides."""
    restore_cosmo = patch(subhaloModule, 'getSimCosmology',
                          lambda simName: FlatLambdaCDM(H0=70., Om0=0.3))
    try:
        root = fakeProgenitor('fake', 3, 0)
        mergers = Subhalo.getBasicMergerHistory(
            root, partType='stars', minLogMainProgMaxPastMass=0.)
        assert len(mergers['WhenMergerMainProgSnapNum']) == 1
        assert mergers['WhenMergerMainProgSnapNum'][0] == 2
        assert mergers['WhenMergerMainProgSubfindID'][0] == 1
        assert mergers['WhenMergerNextProgSubfindID'][0] == 4
        assert mergers['WhenMergerMainProgMaxPastStarsMass'][0] == 8.
        assert mergers['WhenMergerNextProgMaxPastStarsMass'][0] == 2.
        assert mergers['WhenMergerMaxPastStarsMassRatio'][0] == 0.25
        # both sides peak at the same snapshot in this tree
        assert mergers['WhenMergerMainProgTmaxStarsMass'][0] == 8.
        assert mergers['WhenMergerNextProgTmaxStarsMass'][0] == 2.
        assert mergers['WhenMergerTmaxStarsMassRatio'][0] == 0.25
        assert mergers['RootDescendantSnapNum'][0] == 3
        # the mass floor drops the merger
        assert len(Subhalo.getBasicMergerHistory(
            root, partType='stars', minLogMainProgMaxPastMass=12.)
            ['WhenMergerMainProgSnapNum']) == 0
    finally:
        restore_cosmo()


def test_a_main_progenitor_without_mass_at_t_max():
    """Zero mass at t_max gives a ratio of zero, not a missing one."""
    tree = {
        'SubhaloID': np.array([10, 11, 12, 13, 14]),
        'SnapNum': np.array([3, 2, 1, 2, 1]),
        'SubfindID': np.array([0, 1, 2, 3, 4]),
        'FirstProgenitorID': np.array([11, 12, -1, 14, -1]),
        'NextProgenitorID': np.array([-1, 13, -1, -1, -1]),
        'MainLeafProgenitorID': np.array([12, 12, 12, 14, 14]),
        'SubhaloMassType': np.array([
            [0., 0., 0., 0., 5., 0.],
            [0., 0., 0., 0., 3., 0.],
            [0., 0., 0., 0., 0., 0.],
            [0., 0., 0., 0., 4., 0.],
            [0., 0., 0., 0., 6., 0.],
        ]),
    }
    restore_cosmo = patch(subhaloModule, 'getSimCosmology',
                          lambda simName: FlatLambdaCDM(H0=70., Om0=0.3))
    restore_tree = patch(fakeProgenitor, 'getTree',
                         lambda self, treeType: tree)
    try:
        root = fakeProgenitor('fake', 3, 0)
        mergers = Subhalo.getBasicMergerHistory(
            root, partType='stars', minLogMainProgMaxPastMass=0.)
        assert mergers['WhenMergerMainProgTmaxStarsMass'][0] == 0.
        assert mergers['WhenMergerTmaxStarsMassRatio'][0] == 0.
        assert mergers['WhenMergerMaxPastStarsMassRatio'][0] == 0.5
        # a zero ratio is a merger only in the unequal half of the range
        kept = Subhalo.getMergerHistory(
            root, partType='stars', massRatioRange=(0., 0.1),
            minLogMainProgMaxPastMass=0.)
        assert len(kept['WhenMergerMainProgSnapNum']) == 1
    finally:
        restore_tree()
        restore_cosmo()


def test_the_two_mass_ratio_definitions_of_a_merger():
    """The ratio at t_max differs from the ratio of the two maxima."""
    restore_cosmo = patch(subhaloModule, 'getSimCosmology',
                          lambda simName: FlatLambdaCDM(H0=70., Om0=0.3))
    restore_tree = patch(fakeProgenitor, 'getTree',
                         lambda self, treeType: _PEAK_TREE)
    try:
        root = fakeProgenitor('fake', 3, 0)
        mergers = Subhalo.getBasicMergerHistory(
            root, partType='stars', minLogMainProgMaxPastMass=0.)
        assert mergers['WhenMergerMainProgMaxPastStarsMass'][0] == 9.
        assert mergers['WhenMergerNextProgMaxPastStarsMass'][0] == 6.
        assert mergers['WhenMergerMaxPastStarsMassRatio'][0] == 6. / 9.
        assert mergers['WhenMergerMainProgTmaxStarsMass'][0] == 2.
        assert mergers['WhenMergerNextProgTmaxStarsMass'][0] == 6.
        assert mergers['WhenMergerTmaxStarsMassRatio'][0] == 2. / 6.
        # each definition keeps the merger through its own ratio
        for definition, lower in (('maxPast', 0.6), ('tmax', 0.3)):
            kept = Subhalo.getMergerHistory(
                root, partType='stars', massRatioRange=(lower, 1.),
                minLogMainProgMaxPastMass=0., definition=definition)
            assert len(kept['WhenMergerMainProgSnapNum']) == 1
        # a 0.67 pair by its maxima is a 0.33 pair at t_max
        assert len(Subhalo.getMergerHistory(
            root, partType='stars', massRatioRange=(0.6, 1.),
            minLogMainProgMaxPastMass=0., definition='tmax')
            ['WhenMergerMainProgSnapNum']) == 0
    finally:
        restore_tree()
        restore_cosmo()


def test_a_main_progenitor_that_appears_after_t_max():
    """No main-progenitor mass at t_max means no ratio at t_max."""
    restore_cosmo = patch(subhaloModule, 'getSimCosmology',
                          lambda simName: FlatLambdaCDM(H0=70., Om0=0.3))
    restore_tree = patch(fakeProgenitor, 'getTree',
                         lambda self, treeType: _LATE_TREE)
    try:
        root = fakeProgenitor('fake', 6, 0)
        mergers = Subhalo.getBasicMergerHistory(
            root, partType='stars', minLogMainProgMaxPastMass=0.)
        assert np.isnan(mergers['WhenMergerMainProgTmaxStarsMass'][0])
        assert np.isnan(mergers['WhenMergerTmaxStarsMassRatio'][0])
        # 7 / 9 through its reciprocal is one ulp off the quotient
        assert abs(mergers['WhenMergerMaxPastStarsMassRatio'][0]
                   - 7. / 9.) < 1e-12
        # the tmax definition cannot weigh it, so no ratio range admits it
        assert len(Subhalo.getMergerHistory(
            root, partType='stars', massRatioRange=(0., 1.),
            minLogMainProgMaxPastMass=0., definition='tmax')
            ['WhenMergerMainProgSnapNum']) == 0
        assert len(Subhalo.getMergerHistory(
            root, partType='stars', massRatioRange=(0.7, 1.),
            minLogMainProgMaxPastMass=0., definition='maxPast')
            ['WhenMergerMainProgSnapNum']) == 1
    finally:
        restore_tree()
        restore_cosmo()


def test_a_mass_ratio_range_outside_the_unit_interval_is_an_error():
    """The ratio is read as min(ratio, 1 / ratio), so it is at most 1."""
    restore_cosmo = patch(subhaloModule, 'getSimCosmology',
                          lambda simName: FlatLambdaCDM(H0=70., Om0=0.3))
    try:
        for kwargs in ({'massRatioRange': (2., 2.)},
                       {'massRatioRange': (-0.1, 1.)},
                       {'massRatioRange': (0.1, 2.)},
                       {'massRatioRange': (0.5, 0.2)},
                       {'massRatioRange': (0.1, 0.1)},
                       {'massRatioRange': (1., 1.)},
                       {'massRatioRange': 0.1},
                       {'massRatioRange': (0.1, 0.2, 0.3)}):
            try:
                Subhalo.getMergerHistory(fakeProgenitor('fake', 3, 0),
                                         partType='stars', **kwargs)
            except ValueError as err:
                assert 'massRatioRange' in str(err), (kwargs, err)
            else:
                raise AssertionError(f'{kwargs} did not raise')
        # a lower end of zero asks for no lower cut
        kept = Subhalo.getMergerHistory(
            fakeProgenitor('fake', 3, 0), partType='stars',
            massRatioRange=(0., 1.), minLogMainProgMaxPastMass=0.)
        assert len(kept['WhenMergerMainProgSnapNum']) == 1
        # the definition has to be one the code knows
        try:
            Subhalo.getMergerHistory(fakeProgenitor('fake', 3, 0),
                                     partType='stars', definition='peak')
        except ValueError as err:
            assert 'tmax' in str(err) and 'maxPast' in str(err)
        else:
            raise AssertionError('an unknown definition did not raise')
    finally:
        restore_cosmo()


def test_when_the_subhalo_became_central():
    """The answer is the earliest snapshot whose branch stays central."""
    tree = dict(_MPB)
    tree['SubfindID'] = np.array([0, 1, 2, 3])
    tree['GroupFirstSub'] = np.array([0, 1, 1, 3])
    restore_tree = patch(fakeSubhalo, 'getTree',
                         lambda self, treeType: tree)
    restore_header = patch(
        subhaloModule, 'getSnapHeader',
        lambda simName, snapnum: {'Redshift': 0.1 * snapnum})
    restore_cosmo = patch(subhaloModule, 'getSimCosmology',
                          lambda simName: FlatLambdaCDM(H0=70., Om0=0.3))
    try:
        snapnum, redshift, lookback = fakeSubhalo(snapnum=3, sfid=0) \
            .getWhenAlwaysCentral()
        assert snapnum == 2
        assert np.isclose(redshift, 0.2)
        assert lookback > 0.
    finally:
        restore_cosmo()
        restore_header()
        restore_tree()


def test_a_subhalo_outside_every_tree():
    """No tree means a False answer, and a clear error from the readers."""
    restore = patch(groupdataaccess.auto, 'getSubhaloTree',
                    lambda simName, snapnum, sfid, treeType: None)
    # the fake replaces getTree, so ask for the real reader here
    restore_tree = patch(fakeSubhalo, 'getTree',
                         lambda self, treeType: Subhalo.getTree(
                             self, treeType))
    try:
        subhalo = fakeSubhalo()
        assert subhalo.inTree() is False
        try:
            subhalo.getTree('sublink_mpb')
        except ValueError as err:
            assert 'is not in a sublink_mpb tree' in str(err)
        else:
            raise AssertionError('a missing tree did not raise')
    finally:
        restore_tree()
        restore()


def test_the_energy_of_every_particle_follows_its_id():
    """The halo energies align with the particles, not with the sorted IDs."""
    subhalo = fakeSubhalo()
    subhalo.center_velocity = np.zeros(3)
    own = subhalo.getParts('stars')  # ids [7, 5, 6]
    subhalo.getAllParts = lambda **kwargs: dict(own)
    subhalo.getFoFHaloInstance = lambda: fakeHalo(subhalo)
    unit = units.Msun * units.km**2 / units.s**2
    # the halo holds the same particles as [5, 6, 7], so a match by position
    # would permute the three energies
    restore = noSoftening()
    try:
        from_subhalo = subhalo.getPartsEnergy(dict(own))
        from_halo = subhalo.getPartsEnergy(dict(own), potential_source='halo')
    finally:
        restore()
    assert np.allclose(from_halo.gravitational_energy.to_value(unit),
                       from_subhalo.gravitational_energy.to_value(unit))
    assert np.allclose(
        from_halo.mechanical_energy.to_value(unit),
        from_halo.kinetic_energy.to_value(unit)
        + from_halo.gravitational_energy.to_value(unit))


def noSoftening():
    """Replace the softening of the snapshot, which the fake one has not."""
    return patch(subhaloModule, 'getSnapPhySoftening', lambda *args: 0.)


def _twoParticles():
    """Two equal masses at rest, one comoving kpc apart."""
    return {
        'count': 2,
        'ParticleIDs': np.array([7, 5]),
        'Masses': np.full(2, 0.25),
        'Coordinates': np.array([[5., 5., 5.], [5., 5., 6.]]),
        'Velocities': np.zeros((2, 3)),
    }


def test_the_energy_from_the_particles_of_the_subhalo():
    """Two equal masses bind each other by -G m^2 / r, not by the host."""
    subhalo = fakeSubhalo()
    subhalo.center_velocity = np.zeros(3)
    pairs = _twoParticles()
    subhalo.getAllParts = lambda **kwargs: dict(pairs)
    restore = noSoftening()
    try:
        energy = subhalo.getPartsEnergy(dict(pairs))
    finally:
        restore()
    mass = 0.25 * 1e10 * units.Msun / 0.7
    distance = 1. * units.kpc / 0.7
    expected = (-const.G * mass**2. / distance).to(
        units.Msun * units.km**2 / units.s**2)
    unit = units.Msun * units.km**2 / units.s**2
    assert np.allclose(energy.gravitational_energy.to_value(unit),
                       np.full(2, expected.value))


def test_a_bad_potential_source_is_an_error():
    """Only the subhalo and its host halo can give the potential."""
    subhalo = fakeSubhalo()
    parts = subhalo.getParts('stars')
    try:
        subhalo.getPartsEnergy(parts, potential_source='both')
    except ValueError as err:
        assert 'potential_source' in str(err)
    else:
        raise AssertionError('an unknown potential source did not raise')


def test_the_binding_energy_of_two_equal_masses():
    """With no motion, the binding energy per mass is +G m / r."""
    subhalo = fakeSubhalo()
    subhalo.center_velocity = np.zeros(3)
    pairs = _twoParticles()
    subhalo.getAllParts = lambda **kwargs: dict(pairs)
    restore = noSoftening()
    try:
        particles = subhalo.getPartsBindingEnergy(dict(pairs))
    finally:
        restore()
    mass = 0.25 * 1e10 * units.Msun / 0.7
    distance = 1. * units.kpc / 0.7
    # the potential energy is negative, and the binding energy flips it
    expected = (const.G * mass / distance).to(units.km**2 / units.s**2)
    assert np.allclose(
        particles.binding_energy.to_value(units.km**2 / units.s**2),
        np.full(2, expected.value))


def test_the_binding_energy_is_per_unit_mass():
    """The binding energy is minus the mechanical energy over the mass."""
    subhalo = fakeSubhalo()
    subhalo.center_velocity = np.zeros(3)
    pairs = _twoParticles()
    subhalo.getAllParts = lambda **kwargs: dict(pairs)
    restore = noSoftening()
    try:
        particles = subhalo.getPartsBindingEnergy(dict(pairs))
    finally:
        restore()
    assert np.allclose(
        (particles.binding_energy * particles.masses).to_value(
            units.Msun * units.km**2 / units.s**2),
        -particles.mechanical_energy.to_value(
            units.Msun * units.km**2 / units.s**2))


def test_an_empty_selection_has_no_binding_energy():
    """An empty selection comes back as it went in, like the energies above."""
    subhalo = fakeSubhalo()
    pairs = _twoParticles()
    empty = dict(pairs)
    empty['count'] = 0
    assert subhalo.getPartsBindingEnergy(empty) is empty


def test_a_binding_energy_without_particle_ids_raises():
    """The potential is matched by ID, so the IDs are required."""
    subhalo = fakeSubhalo()
    pairs = _twoParticles()
    del pairs['ParticleIDs']
    try:
        subhalo.getPartsBindingEnergy(dict(pairs))
    except ValueError as err:
        assert 'no ParticleIDs' in str(err)
    else:
        raise AssertionError('a selection without IDs did not raise')


def test_an_empty_selection_has_no_energy():
    """An empty selection comes back as it went in, without an instance."""
    subhalo = fakeSubhalo()
    parts = subhalo.getParts('stars')
    parts['count'] = 0
    assert subhalo.getPartsEnergy(parts) is parts


def test_energy_without_particle_ids_is_an_error():
    """The halo energies are matched by ID, so the IDs are required."""
    subhalo = fakeSubhalo()
    parts = subhalo.getParts('stars')
    del parts['ParticleIDs']
    try:
        subhalo.getPartsEnergy(parts)
    except ValueError as err:
        assert 'no ParticleIDs' in str(err)
    else:
        raise AssertionError('a selection without IDs did not raise')


def test_the_birth_origin_of_the_stars():
    """Born in a row of the branch marks a star in situ."""
    restore_tree = patch(fakeSubhalo, 'getTree',
                         lambda self, treeType: _BRANCH)
    restore_subhalo = patch(subhaloModule, 'Subhalo', fakeProgenitor)
    lbtime = lambda simName, snapnum: 100. - snapnum  # noqa: E731
    restore_lbtime = patch(subhaloModule, 'getSnapLookbackTime', lbtime)
    # getStarsBornAtSnapshot() reads the lookback time through its own module
    restore_group_lbtime = patch(groupModule, 'getSnapLookbackTime', lbtime)
    restore_table = patch(auto, 'getSnapLookbackTime', lbtime)
    auto._getSnapLookbackTimes.cache_clear()
    try:
        stars = fakeSubhalo(snapnum=15).getStarsBirthOrigin(parallel=False)
    finally:
        auto._getSnapLookbackTimes.cache_clear()
        restore_table()
        restore_group_lbtime()
        restore_lbtime()
        restore_subhalo()
        restore_tree()
    # 102 was born before the branch starts, so its origin is unknown; 104 was
    # born elsewhere and joined the branch later
    assert np.allclose(stars['BirthInSitu'], [1., np.nan, 1., 0., 1.],
                       equal_nan=True)
    # 0.7 ckpc/h at a = 1 and h = 0.7 is 1 kpc
    assert np.allclose(stars['BirthReDist'], [1., np.nan, 2., np.nan, 3.],
                       equal_nan=True)


def test_when_the_stars_enter_the_branch():
    """The first row that holds a star is the snapshot it joined."""
    restore_tree = patch(fakeSubhalo, 'getTree',
                         lambda self, treeType: _BRANCH)
    restore_subhalo = patch(subhaloModule, 'Subhalo', fakeProgenitor)
    restore_lbtime = patch(subhaloModule, 'getSnapLookbackTime',
                           lambda simName, snapnum: 100. - snapnum)
    restore_redshift = patch(subhaloModule, 'getSnapRedshift',
                             lambda simName, snapnum: float(snapnum))
    try:
        enter = fakeSubhalo(snapnum=15) \
            .getWhenStarsEnterMainProgenitorBranch(parallel=False)
    finally:
        restore_redshift()
        restore_lbtime()
        restore_subhalo()
        restore_tree()
    assert np.array_equal(enter['ParticleIDs'], _STARS['ParticleIDs'])
    assert enter['EnterMainBranchSnapNum'].dtype == int
    assert np.array_equal(enter['EnterMainBranchSnapNum'],
                          [13, 13, 14, 15, 15])
    assert np.allclose(enter['EnterMainBranchRedshift'],
                       [13., 13., 14., 15., 15.])
    assert np.allclose(enter['EnterMainBranchLookbackTime'],
                       [87., 87., 86., 85., 85.])


def test_no_stars_means_no_origin():
    """An empty selection crosses no tree and comes back empty."""
    restore = patch(fakeSubhalo, 'getRealStars',
                    lambda self, **kwargs: {'count': 0})
    try:
        stars = fakeSubhalo().getStarsBirthOrigin(parallel=False)
        assert stars['BirthInSitu'].size == 0
        assert stars['BirthReDist'].size == 0
        enter = fakeSubhalo().getWhenStarsEnterMainProgenitorBranch(
            parallel=False)
        assert enter['EnterMainBranchSnapNum'].size == 0
        assert enter['ParticleIDs'].size == 0
    finally:
        restore()


def test_the_neighbours_within_a_radius():
    """The neighbours wrap around the box, and exclude the subhalo itself."""
    positions = np.array([
        [5., 5., 5.],      # id 0: the subhalo itself
        [10., 5., 5.],     # id 1: 5 ckpc/h away
        [995., 5., 5.],    # id 2: 990 ckpc/h away, 10 across the box edge
        [200., 5., 5.],    # id 3: 195 ckpc/h away
    ])
    restore = patch(il.groupcat, 'loadSubhalos',
                    lambda basePath, snapnum, fields: positions)
    try:
        subhalo = fakeSubhalo(sfid=0)
        assert np.array_equal(subhalo.getNeighborsID(20.),
                              np.array([1, 2]))
        assert subhalo.getNeighborsID(-1.).size == 0
    finally:
        restore()


def test_a_catalog_already_read_is_reused():
    """A catalog passed in is used; the snapshot is not read again."""
    positions = np.array([[5., 5., 5.], [10., 5., 5.], [995., 5., 5.]])
    catalog = {'SubhaloPos': positions}
    restore = patch(il.groupcat, 'loadSubhalos',
                    lambda basePath, snapnum, fields: 1. / 0.)
    try:
        subhalo = fakeSubhalo(sfid=0)
        assert np.array_equal(
            subhalo.getNeighborsID(20., all_subhaloes_this_snap=catalog),
            np.array([1, 2]))
    finally:
        restore()


def test_a_named_radius_becomes_a_number():
    """A named radius resolves against the bases that getParts uses."""
    fake = types.SimpleNamespace(
        fofinfo={'Group_R_Crit200': 40.},
        info={'SubhaloHalfmassRadType': np.array([0., 0., 0., 0., 2., 0.])})
    assert Subhalo._getOuterRadiusInCkpc(fake, 'R200') == 40.
    assert Subhalo._getOuterRadiusInCkpc(fake, '0d1R200') == 4.
    assert Subhalo._getOuterRadiusInCkpc(fake, '2Re') == 4.
    assert Subhalo._getOuterRadiusInCkpc(fake, 12.5) == 12.5
    assert Subhalo._getOuterRadiusInCkpc(fake, 12) == 12.
    for bad in ([0., 10.], (0., 10.), 'R500', None):
        with pytest.raises(TypeError):
            Subhalo._getOuterRadiusInCkpc(fake, bad)


def test_the_stellar_circularities_are_read():
    """The supplementary reader takes three arguments, not four."""
    restore = patch(subhaloModule, 'getSubhaloStellarCirc',
                    lambda simName, snapnum, sfid: {'CircAbove07Frac': 0.5})
    try:
        subhalo = fakeSubhalo()
        assert subhalo.getStellarCirc() is None
        assert subhalo.circ == {'CircAbove07Frac': 0.5}
    finally:
        restore()


class _BranchRow:
    """A subhalo of the main progenitor branch, with a given angle."""

    def __init__(self, lookbacktime, angle):
        self.lookbacktime = lookbacktime
        self.angle = angle

    def getStarFormationMisalignmentAngle(self, within_ckpch, **kwargs):
        return self.angle


def misalignment_tree(snapnums, star_masses=None):
    """A main progenitor branch of the given snapshots."""
    count = len(snapnums)
    tree = {'SnapNum': np.array(snapnums),
            'SubfindID': np.zeros(count, dtype=int)}
    if star_masses is not None:
        mass = np.zeros((count, 6))
        mass[:, 4] = star_masses
        tree['SubhaloMassType'] = mass
    return tree


def weighted_angle(tree, rows, definition, stars=None):
    """Call the weighted angle with stand-in rows of the branch."""
    subhalo = Subhalo.__new__(Subhalo)  # nothing is read, so no __init__
    subhalo.simName = 'TNG100-1'
    subhalo.snapnum = 99
    subhalo.sfid = 7
    subhalo.getTree = lambda treeType: tree
    if stars is not None:
        subhalo.getStarsBirthOrigin = lambda **kwargs: stars
    restore = patch(subhaloModule, 'Subhalo',
                    lambda simName, snapnum, sfid: rows[int(snapnum)])
    try:
        return subhalo.getStarFormationMassWeightedMisalignmentAngle(
            definition=definition, parallel=False)
    finally:
        restore()


def branch_rows(snapnums, lookbacktimes, angles):
    """One stand-in per snapshot of the branch."""
    return {int(snap): _BranchRow(float(lbtime), float(angle))
            for snap, lbtime, angle in zip(snapnums, lookbacktimes, angles)}


_INSITU_STARS = {'count': 4,
                 'Masses': np.array([1., 1., 1., 1.]),
                 'BirthLookbackTime': np.array([0.5, 1.5, 3., 5.]),
                 'BirthInSitu': np.ones(4)}


def test_an_unknown_misalignment_weight_definition_is_an_error():
    """A definition the code does not know is refused before any work."""
    with pytest.raises(ValueError, match='insitu'):
        weighted_angle(misalignment_tree([99]), {}, 'sales')


def test_the_insitu_weights_hold_every_star():
    """The last interval counts the stars older than the oldest snapshot."""
    tree = misalignment_tree([99, 90, 80])
    rows = branch_rows([99, 90, 80], [0., 2., 4.], [10., 20., 30.])
    assert weighted_angle(tree, rows, 'insitu', stars=_INSITU_STARS) == 17.5


def test_the_insitu_weights_drop_an_accreted_star():
    """A star that formed elsewhere does not weigh its birth time."""
    tree = misalignment_tree([99, 90, 80])
    rows = branch_rows([99, 90, 80], [0., 2., 4.], [10., 20., 30.])
    stars = {'count': 2,
             'Masses': np.array([1., 3.]),
             'BirthLookbackTime': np.array([0.5, 5.]),
             'BirthInSitu': np.array([1., 0.])}
    assert weighted_angle(tree, rows, 'insitu', stars=stars) == 10.


def test_the_growth_weights_can_be_negative():
    """The form of Zeng et al. 2024 subtracts a loss of stellar mass."""
    tree = misalignment_tree([99, 90, 80, 70], [10., 12., 5., 0.])
    rows = branch_rows([99, 90, 80, 70], [0., 2., 4., 6.],
                       [30., 60., 90., 0.])
    # weights (-0.2, 0.7, 0.5) against angles (30, 60, 90)
    assert weighted_angle(tree, rows, 'growth') == 81.


def test_a_missing_angle_takes_its_weight_away():
    """A snapshot without an angle is left out of the mean and the weights."""
    tree = misalignment_tree([99, 90, 80])
    rows = branch_rows([99, 90, 80], [0., 2., 4.], [10., np.nan, 30.])
    assert abs(weighted_angle(tree, rows, 'insitu', stars=_INSITU_STARS)
               - 12.5 / 0.75) < 1e-12


def test_a_galaxy_without_stars_has_no_weighted_angle():
    """No star means no weight, not a weight of zero."""
    tree = misalignment_tree([99, 90], [0., 0.])
    rows = branch_rows([99, 90], [0., 2.], [10., 20.])
    empty = {'count': 0, 'Masses': np.array([]),
             'BirthLookbackTime': np.array([]), 'BirthInSitu': np.array([])}
    assert np.isnan(weighted_angle(tree, rows, 'insitu', stars=empty))
    assert np.isnan(weighted_angle(tree, rows, 'growth'))


if __name__ == '__main__':
    checks = [obj for name, obj in sorted(globals().items())
              if name.startswith('test_') and callable(obj)]
    for check in checks:
        check()
        print(f'PASS {check.__name__}')
    print(f'{len(checks)} checks passed')
