import numpy
import xarray
from typing import Union

from m_dating.config.radar import Elevation
from m_dating.config.meso import InnerNearFarThreshold

import logging
logger = logging.getLogger(__name__)


def get_piecewise_linear_range_dependent_thresholds(ranges: numpy.ndarray, range_knots: list, thresholds: list):
    if len(range_knots) != len(thresholds):
        logger.error("Expected lists of equal size")


def replicate_along_dimensions(array: numpy.ndarray, shape: tuple[int, ...]) -> numpy.ndarray:
    return numpy.ones(shape)*array



def range_dependent_thresholds(
    ranges: numpy.ndarray,
    threshold_ranges: list,
    thresholds: list,
) -> numpy.ndarray:
    """
    Calculate range-dependent thresholds for azimuthal shear.

    Parameters
    ----------
    ranges : numpy.ndarray
        Array of ranges.
    threshold_ranges : list
        Range values at which the thresholds are defined.
    thresholds : list
        Threshold values corresponding to each threshold range.

    Returns
    -------
    numpy.ndarray
        Array of range-dependent thresholds.
    """
    return numpy.interp(ranges, threshold_ranges, thresholds)


def threshold_for_ranges(ranges: numpy.ndarray,
                          threshold_settings: InnerNearFarThreshold) -> numpy.ndarray:
    """Calculate the range-dependent threshold defined by an inner/near/far threshold config."""
    return range_dependent_thresholds(
        ranges,
        [0, threshold_settings.range_near, threshold_settings.range_far],
        [threshold_settings.inner, threshold_settings.near, threshold_settings.far]
    )
