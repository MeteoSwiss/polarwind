"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import numpy
import xarray

from m_dating.config.meso import PreprocSettings
from m_dating.data.sweep import SweepSector
from m_dating.meso.azimuthal_shear import preprocess_dealiased_velocity
from test.utils import make_elevation, make_radar


def _make_sector(azimuths, ranges, data) -> SweepSector:
    array = xarray.DataArray(numpy.asarray(data, dtype=float),
                             dims=("azimuth", "range"),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges,
                             })
    return SweepSector(prod_name="DV",
                       radar=make_radar(),
                       elevation=make_elevation(range_max=max(ranges) + 0.5, azimuth_max_deg=max(azimuths) + 0.5),
                       array=array,
                       cell_id="cell1")


def test_preprocess_dealiased_velocity_skips_convolution_when_out_of_range():
    """When the sector's minimum range is beyond the convolution range, it should be returned unchanged."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0], ranges=[1.5, 2.5, 3.5, 4.5], data=[[1, 2, 3, 4]] * 3)
    settings = PreprocSettings(convolution_kernel_size_px=3, convolution_upper_range=1)

    result = preprocess_dealiased_velocity(sector, settings)

    assert result is sector
    numpy.testing.assert_array_equal(result.array.data, [[1, 2, 3, 4]] * 3)


def test_preprocess_dealiased_velocity_convolves_short_range_bins_only():
    """Convolution should be applied to bins within the convolution range, leaving further bins untouched."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0], ranges=[0.5, 1.5, 2.5, 3.5], data=[[1, 2, 5, 7]] * 3)
    settings = PreprocSettings(convolution_kernel_size_px=3, convolution_upper_range=1.5)

    result = preprocess_dealiased_velocity(sector, settings)

    expected = numpy.array([[4 / 3, 24 / 9, 5.0, 7.0]] * 3)
    numpy.testing.assert_allclose(result.array.data, expected)
