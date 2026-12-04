"""
Process the data of subhaloes in IllustrisTNG.
"""


import numpy as np
import warnings
from functools import cached_property
from ..tools import parallelFunction
from .subhalo import Subhalo


def batchProcessingSubhaloes(
        simName, snapnums, sfids, processing_function,
        parallel=True, n_jobs=-1, backend='loky', **kwargs):

    if len(snapnums) != len(sfids):
        raise ValueError('snapnums and sfids must be of the same length, not '
                         f'{len(snapnums)} and {len(sfids)}')

    def function(simName, snapnum, sfid):
        try:
            subhalo = Subhalo(simName, snapnum, sfid)
            output = processing_function(subhalo, **kwargs)
        # one bad subhalo must not stop a batch of thousands, and the warning
        # carries the type, so a bug inside a method stays visible
        except Exception as error:  # noqa: BLE001
            warnings.warn(
                f'[{simName} {snapnum} {sfid}] failed: '
                f'{type(error).__name__}: {error}')
            output = None
        return output

    count = len(sfids)
    inputs = [
        (simName, snapnums[idx], sfids[idx]) for idx in range(count)
    ]
    outputs = parallelFunction(
            function, inputs,
            parallel=parallel, n_jobs=n_jobs, backend=backend)
    try:
        outputs = np.array(outputs)
    except ValueError:
        # the outputs differ in length (for example a list of progenitors),
        # so they stay a list
        pass

    return outputs


class Subhaloes:

    def __init__(
            self, simName, snapnums, sfids,
            parallel=True, n_jobs=-1, backend='loky'):
        if len(snapnums) != len(sfids):
            raise ValueError('snapnums and sfids must be of the same length, '
                             f'not {len(snapnums)} and {len(sfids)}')
        self.simName = simName
        self.snapnums = snapnums
        self.sfids = sfids
        self.count = len(sfids)
        self.parallel = parallel
        self.n_jobs = n_jobs
        self.backend = backend
        self.data = {}
        self.data['SnapNum'] = snapnums
        self.data['SubfindID'] = sfids

    def _run(self, processing_function, **kwargs):
        """ Run one Subhalo method over every subhalo of this set. """
        return batchProcessingSubhaloes(
            simName=self.simName,
            snapnums=self.snapnums,
            sfids=self.sfids,
            processing_function=processing_function,
            parallel=self.parallel,
            n_jobs=self.n_jobs,
            backend=self.backend,
            **kwargs,
        )

    # cosmic time

    def getRedshift(self):
        """ Get the redshift of these subhaloes. """
        outputs = self._run(Subhalo.getRedshift)
        self.data['Redshift'] = outputs
        return outputs

    @cached_property
    def redshifts(self):
        return self.getRedshift()

    def getLookbackTime(self):
        """ Get the lookback time of these subhaloes. """
        outputs = self._run(Subhalo.getLookbackTime)
        self.data['LookbackTime'] = outputs
        return outputs

    @cached_property
    def lookbacktimes(self):
        return self.getLookbackTime()

    def getScaleFactor(self):
        """ Get the comoving scale factor (a=1/(1+z)) of these subhaloes. """
        outputs = self._run(Subhalo.getScaleFactor)
        self.data['ScaleFactor'] = outputs
        return outputs

    # basic info

    def getInfoField(self, field):
        """ Get specific data field of these subhaloes,
        from the group catalog information. """
        def processing_function(subhalo, field):
            return subhalo.info[field]

        outputs = self._run(processing_function, field=field)
        self.data[field] = outputs
        return outputs

    def getFoFHaloInfoField(self, field):
        """ Get specific data field of the host FoF halo of these subhaloes,
        from the group catalog information. """
        def processing_function(subhalo, field):
            return subhalo.fofinfo[field]

        outputs = self._run(processing_function, field=field)
        self.data[field] = outputs
        return outputs

    # particles: mass, radius, ...

    def getPartsMass(self, partType, **kwargs):
        """ Get the mass (sum) of particles of these subhaloes. """
        return self._run(Subhalo.getPartsMass, partType=partType, **kwargs)

    def getPartsHalfMassRadius(self, partType, **kwargs):
        """ Get the half mass radius [ckpc/h] of particles. """
        return self._run(Subhalo.getPartsHalfMassRadius, partType=partType,
                         **kwargs)

    def getPartsContainCertainMassFracRadius(
            self, partType, target_mass_frac, **kwargs):
        """ Get radius [ckpc/h] containing a specific target mass fraction. """
        return self._run(Subhalo.getPartsContainCertainMassFracRadius,
                         partType=partType,
                         target_mass_frac=target_mass_frac, **kwargs)

    def getGasContainCertainSFRFracRadius(self, target_sfr_frac, **kwargs):
        """ Get radius [ckpc/h] containing a specific fraction of SFR. """
        return self._run(Subhalo.getGasContainCertainSFRFracRadius,
                         target_sfr_frac=target_sfr_frac, **kwargs)

    # kinematic

    def getAngularMomentum(self, partType, **kwargs):
        """ Get the (specific) angular momentum [kpc*km/s]
        of these subhaloes. """
        return self._run(Subhalo.getAngularMomentum, partType=partType,
                         **kwargs)

    def getAllPartsAngularMomentum(self, **kwargs):
        """ Get the total (specific) angular momentum of all types of particles
        of these subhaloes. """
        return self._run(Subhalo.getAllPartsAngularMomentum, **kwargs)

    def getPartsCircularities(self, partType, **kwargs):
        """ Get the particles with their circularities: one Particles per
        subhalo, or the empty dict of a subhalo that has none. """
        return self._run(Subhalo.getPartsCircularities, partType=partType,
                         **kwargs)

    def getKinematicBulgeFraction(self, partType, **kwargs):
        """ Get the (stellar/gas/...) kinematic bulge fraction
        of these subhaloes. """
        return self._run(Subhalo.getKinematicBulgeFraction,
                         partType=partType, **kwargs)

    def getKinematicKappa(self, partType, **kwargs):
        """ Get the kappa parameter of these subhaloes. """
        return self._run(Subhalo.getKinematicKappa, partType=partType,
                         **kwargs)

    def getStarFormationMisalignmentAngle(self, **kwargs):
        """ Get the star-formation misalignment angle [degree] (i.e., the angle
        between the angular momentum direction of cold gas and stars) of these
        subhaloes. (See Zeng et al. 2024 for details.) """
        return self._run(Subhalo.getStarFormationMisalignmentAngle, **kwargs)

    # environment

    def getVolumeNumberDensity(self, **kwargs):
        """ Get the galaxy volume number density in physical (Mpc/h)^-3. """
        return self._run(Subhalo.getVolumeNumberDensity, **kwargs)

    # host FoF halo

    def getSpinParameter(self, **kwargs):
        """ Get the spin parameter of these (central) subhaloes. """
        return self._run(Subhalo.getSpinParameter, **kwargs)

    # collisionless dynamics

    def getConvergenceRadius(self, **kwargs):
        """ Get the 'convergence radius' [ckpc/h] corresponding to
        scaled relaxation time = 1. of these subhaloes.
        """
        outputs = self._run(Subhalo.getConvergenceRadius, **kwargs)
        self.data['ConvergenceRadius'] = outputs
        return outputs

    # supplementary data catalogs

    def getStellarCirc(self, circType='CircTwiceBelow0Frac'):
        """ Get the stellar circularities information of these subhaloes. """
        def processing_function(subhalo, circType):
            subhalo.getStellarCirc()
            if subhalo.circ:
                return subhalo.circ[circType]
            else:
                return np.nan

        outputs = self._run(processing_function, circType=circType)
        self.data[circType] = outputs
        return outputs

    def getStellarAssembly(self, assemblyType='StellarMassInSitu'):
        """ Get the stellar assembly information of these subhaloes. """
        def processing_function(subhalo, assemblyType):
            subhalo.getStellarAssembly()
            if subhalo.stellar_assembly:
                return subhalo.stellar_assembly[assemblyType]
            else:
                return np.nan

        outputs = self._run(processing_function, assemblyType=assemblyType)
        self.data[assemblyType] = outputs
        return outputs

    def getFoFHaloStructure(self, strucType='c200c', warning=True):
        """ Get the structural properties information of these subhaloes. """
        def processing_function(subhalo, strucType, warning):
            subhalo.getStructuralProperties(warning=warning)
            if subhalo.structural_properties:
                return subhalo.structural_properties[strucType]
            else:
                return np.nan

        return self._run(processing_function, strucType=strucType,
                         warning=warning)

    # merger tree

    def getProgenitorsID(self, target_snapnum, only_main=True, **kwargs):
        """ Get the (subfind) ID(s) of the main progenitor(s)
        of these subhaloes. """
        return self._run(Subhalo.getProgenitorsID,
                         target_snapnum=target_snapnum, only_main=only_main,
                         **kwargs)

    def getMainLeafProgenitor(self):
        """ Find the earliest progenitors of these subhaloes. """
        return self._run(Subhalo.getMainLeafProgenitor)
