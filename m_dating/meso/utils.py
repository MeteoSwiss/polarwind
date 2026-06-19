import numpy


import logging
logger = logging.getLogger(__name__)

def get_piecewise_linear_range_dependent_thresholds(ranges: numpy.ndarray, range_knots: list, thresholds: list):
    if len(range_knots) != len(thresholds):
        logger.error("Expected lists of equal size")
