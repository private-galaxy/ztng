"""
Runnable checks of ztng.classes.subhaloes.

Usage:
    python tests/test_subhaloes.py
    pytest tests/test_subhaloes.py

The batch layer is checked against a stand-in for Subhalo that records what
each wrapper passes to it, so the checks need neither data files nor a
network. Only the serial path is checked: the parallel path differs in the
executor alone, and a stand-in cannot cross a process boundary.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ztng.classes import subhaloes as subhaloesModule  # noqa: E402
from ztng.classes.subhaloes import Subhaloes  # noqa: E402


class FakeSubhalo:
    """A Subhalo stand-in that records the arguments it receives."""

    calls = []

    def __init__(self, simName, snapnum, sfid):
        self.simName = simName
        self.snapnum = snapnum
        self.sfid = sfid
        self.info = {'SubhaloMass': 1.0}
        self.fofinfo = {'GroupMass': 2.0}
        self.circ = {'CircTwiceBelow0Frac': 0.3, 'CircAbove07Frac': 0.6}
        self.stellar_assembly = {'StellarMassInSitu': 0.4}
        self.structural_properties = {'c200c': 5.0}


def _recorder(name):
    """Make a method that records its keyword arguments under name."""
    def method(self, **kwargs):
        FakeSubhalo.calls.append((name, kwargs))
        return name
    return method


for _name in ('getRedshift', 'getLookbackTime', 'getScaleFactor',
              'getPartsMass', 'getPartsHalfMassRadius',
              'getPartsContainCertainMassFracRadius',
              'getGasContainCertainSFRFracRadius', 'getAngularMomentum',
              'getAllPartsAngularMomentum', 'getPartsCircularities',
              'getKinematicBulgeFraction', 'getKinematicKappa',
              'getStarFormationMisalignmentAngle', 'getVolumeNumberDensity',
              'getSpinParameter', 'getConvergenceRadius', 'getStellarCirc',
              'getStellarAssembly', 'getStructuralProperties',
              'getProgenitorsID', 'getMainLeafProgenitor'):
    setattr(FakeSubhalo, _name, _recorder(_name))


def patch(target, attribute, value):
    """Replace an attribute, and return the call that puts it back."""
    original = getattr(target, attribute)
    setattr(target, attribute, value)
    return lambda: setattr(target, attribute, original)


def batch(sfids, processing_function):
    """Run the module function over the stand-in subhaloes."""
    restore = patch(subhaloesModule, 'Subhalo', FakeSubhalo)
    try:
        return subhaloesModule.batchProcessingSubhaloes(
            'TNG100-1', [99] * len(sfids), list(sfids), processing_function,
            parallel=False)
    finally:
        restore()


# wrapper, arguments, the calls the stand-in must receive, first output
_CASES = (
    ('getRedshift', (), [('getRedshift', {})], 'getRedshift'),
    ('getLookbackTime', (), [('getLookbackTime', {})], 'getLookbackTime'),
    ('getScaleFactor', (), [('getScaleFactor', {})], 'getScaleFactor'),
    ('getInfoField', ('SubhaloMass',), [], 1.0),
    ('getFoFHaloInfoField', ('GroupMass',), [], 2.0),
    ('getPartsMass', ('stars',), [('getPartsMass', {'partType': 'stars'})],
     'getPartsMass'),
    ('getPartsHalfMassRadius', ('stars',),
     [('getPartsHalfMassRadius', {'partType': 'stars'})],
     'getPartsHalfMassRadius'),
    ('getPartsContainCertainMassFracRadius', ('stars', 0.5),
     [('getPartsContainCertainMassFracRadius',
       {'partType': 'stars', 'target_mass_frac': 0.5})],
     'getPartsContainCertainMassFracRadius'),
    ('getGasContainCertainSFRFracRadius', (0.5,),
     [('getGasContainCertainSFRFracRadius', {'target_sfr_frac': 0.5})],
     'getGasContainCertainSFRFracRadius'),
    ('getAngularMomentum', ('stars',),
     [('getAngularMomentum', {'partType': 'stars'})], 'getAngularMomentum'),
    ('getAllPartsAngularMomentum', (),
     [('getAllPartsAngularMomentum', {})], 'getAllPartsAngularMomentum'),
    ('getPartsCircularities', ('stars',),
     [('getPartsCircularities', {'partType': 'stars'})],
     'getPartsCircularities'),
    ('getKinematicBulgeFraction', ('stars',),
     [('getKinematicBulgeFraction', {'partType': 'stars'})],
     'getKinematicBulgeFraction'),
    ('getKinematicKappa', ('stars',),
     [('getKinematicKappa', {'partType': 'stars'})], 'getKinematicKappa'),
    ('getStarFormationMisalignmentAngle', (),
     [('getStarFormationMisalignmentAngle', {})],
     'getStarFormationMisalignmentAngle'),
    ('getVolumeNumberDensity', (), [('getVolumeNumberDensity', {})],
     'getVolumeNumberDensity'),
    ('getSpinParameter', (), [('getSpinParameter', {})],
     'getSpinParameter'),
    ('getConvergenceRadius', (), [('getConvergenceRadius', {})],
     'getConvergenceRadius'),
    ('getStellarCirc', (), [('getStellarCirc', {})], 0.3),
    ('getStellarCirc', ('CircAbove07Frac',), [('getStellarCirc', {})], 0.6),
    ('getStellarAssembly', (), [('getStellarAssembly', {})], 0.4),
    ('getFoFHaloStructure', (), [('getStructuralProperties',
                                  {'warning': True})], 5.0),
    ('getProgenitorsID', (98,),
     [('getProgenitorsID', {'target_snapnum': 98, 'only_main': True})],
     'getProgenitorsID'),
    ('getMainLeafProgenitor', (), [('getMainLeafProgenitor', {})],
     'getMainLeafProgenitor'),
)


def test_a_length_mismatch_is_an_error():
    """Both ways in refuse lists that do not pair up."""
    with pytest.raises(ValueError, match='same length'):
        Subhaloes('TNG100-1', [99], [1, 2], parallel=False)
    with pytest.raises(ValueError, match='same length'):
        subhaloesModule.batchProcessingSubhaloes(
            'TNG100-1', [99, 99], [1], lambda subhalo: 1., parallel=False)


def test_every_wrapper_forwards_its_arguments():
    """Each wrapper passes the named arguments that its method needs."""
    restore = patch(subhaloesModule, 'Subhalo', FakeSubhalo)
    try:
        subhaloes = Subhaloes('TNG100-1', [99], [7], parallel=False)
        for name, args, expected_calls, expected_output in _CASES:
            FakeSubhalo.calls.clear()
            outputs = getattr(subhaloes, name)(*args)
            assert FakeSubhalo.calls == expected_calls, name
            assert outputs[0] == expected_output, name
    finally:
        restore()


def test_a_failing_subhalo_warns_and_becomes_none():
    """A failure is reported with its type and stays out of the numbers."""
    def boom(subhalo):
        raise AttributeError('a typo in the code')

    with pytest.warns(UserWarning, match='AttributeError'):
        outputs = batch([1, 2], boom)
    assert outputs.shape == (2,)
    assert outputs[0] is None and outputs[1] is None


def test_outputs_of_equal_length_become_an_array():
    """The same number of values per subhalo stacks into a matrix."""
    outputs = batch([1, 2], lambda subhalo: [subhalo.sfid, subhalo.sfid])
    assert isinstance(outputs, np.ndarray)
    assert outputs.shape == (2, 2)
    assert outputs.tolist() == [[1, 1], [2, 2]]


def test_outputs_of_different_length_stay_a_list():
    """A list of progenitors per subhalo cannot stack, so it is not forced."""
    outputs = batch([1, 2], lambda subhalo: np.arange(subhalo.sfid))
    assert isinstance(outputs, list)
    assert [len(outputs[0]), len(outputs[1])] == [1, 2]


def test_the_eight_recording_methods_keep_a_copy():
    """The wrappers that report a field store it under the field name."""
    restore = patch(subhaloesModule, 'Subhalo', FakeSubhalo)
    try:
        subhaloes = Subhaloes('TNG100-1', [99], [7], parallel=False)
        for name, args, key in (('getRedshift', (), 'Redshift'),
                                ('getLookbackTime', (), 'LookbackTime'),
                                ('getScaleFactor', (), 'ScaleFactor'),
                                ('getConvergenceRadius', (),
                                 'ConvergenceRadius'),
                                ('getStellarCirc', (), 'CircTwiceBelow0Frac'),
                                ('getStellarAssembly', (),
                                 'StellarMassInSitu'),
                                ('getInfoField', ('SubhaloMass',),
                                 'SubhaloMass'),
                                ('getFoFHaloInfoField', ('GroupMass',),
                                 'GroupMass')):
            getattr(subhaloes, name)(*args)
            assert key in subhaloes.data, name
    finally:
        restore()


if __name__ == '__main__':
    checks = [obj for name, obj in sorted(globals().items())
              if name.startswith('test_') and callable(obj)]
    for check in checks:
        check()
        print(f'PASS {check.__name__}')
    print(f'{len(checks)} checks passed')
