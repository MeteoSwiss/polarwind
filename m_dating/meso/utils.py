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


def range_dependent_thresholds(ranges: numpy.ndarray, range_knots: list, thresholds: list,
                                min_range: float, max_range: float) -> numpy.ndarray:
    """
    Calculate range-dependent thresholds for azimuthal shear. Add knots at the beginning and end of the range_knots
      list to ensure that the thresholds are defined for all ranges.

    Parameters
    ----------
    ranges : numpy.ndarray
        Array of ranges.
    range_knots : list
        List of range knots.
    thresholds : list
        List of thresholds.

    Returns
    -------
    numpy.ndarray
        Array of range-dependent thresholds.
    """

    range_knots = [min(min_range, range_knots[0])] + range_knots + [max(range_knots[-1], max_range)]
    thresholds = thresholds + [thresholds[-1]]

    # Set range-dependent threshold for azimuthal shear
    return numpy.interp(ranges, range_knots, thresholds)


def threshold_for_ranges(ranges: numpy.ndarray, elevation: Elevation,
                          threshold_settings: InnerNearFarThreshold) -> numpy.ndarray:
    """Calculate the range-dependent threshold defined by an inner/near/far threshold config."""
    return range_dependent_thresholds(
        ranges,
        [threshold_settings.range_near, threshold_settings.range_far],
        [threshold_settings.inner, threshold_settings.near, threshold_settings.far],
        elevation.range_min, elevation.range_max,
    )
