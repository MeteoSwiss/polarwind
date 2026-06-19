import numpy
import xarray

from scipy import ndimage

from m_dating.config.radar import Elevation
from m_dating.config.meso import PatternVectorSettings
from m_dating.data.sweep import SweepSector

import logging
logger = logging.getLogger(__name__)


# TODO take care of different signs
def calculate_pattern_vectors(azimuthal_shear: xarray.DataArray, azimuthal_distance: numpy.ndarray,
                              elevation: Elevation, pattern_vector_settings: PatternVectorSettings) -> xarray.DataArray:

    _e = elevation
    _s = pattern_vector_settings
    if azimuthal_shear.dims[0] != azimuthal_shear.azimuth_deg.name:
        logger.error("Azimuthal direction expected along dimension 0")

    range_dependent_thresholds = numpy.interp(
        azimuthal_shear.range.data,
        [numpy.min([_e.range_min, _s.range_near]), _s.range_near, _s.range_far, numpy.max([_s.range_far,_e.range_max])],
        [_s.min_shear_near, _s.min_shear_near, _s.min_shear_far, _s.min_shear_far])


    pattern_vector_mask = (azimuthal_shear >= range_dependent_thresholds)
    labels, _ = ndimage.label(pattern_vector_mask, structure=[[0,1,0]]*3)

    sizes_px = numpy.bincount(labels.ravel())
    sizes_physical = numpy.bincount(labels.ravel(),
                                    weights=(azimuthal_distance*numpy.ones(azimuthal_shear.shape)).ravel())

    pattern_vector_labels = (sizes_px >= pattern_vector_settings.min_length_px) & (sizes_physical >= pattern_vector_settings.min_length)
    pattern_vector_labels[0] = False

    shear_group_mask = xarray.zeros_like(azimuthal_shear)
    shear_group_mask.data = pattern_vector_labels[labels]

    return shear_group_mask
