"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import logging

import numpy

from polarwind.config.meso import InnerNearFarThreshold

logger = logging.getLogger(__name__)


def threshold_for_ranges(ranges: numpy.ndarray, threshold_settings: InnerNearFarThreshold) -> numpy.ndarray:
    """Calculate the range-dependent threshold defined by an inner/near/far threshold config."""
    return numpy.interp(ranges,
                        [threshold_settings.range_inner, threshold_settings.range_near, threshold_settings.range_far],
                        [threshold_settings.inner, threshold_settings.near, threshold_settings.far])
