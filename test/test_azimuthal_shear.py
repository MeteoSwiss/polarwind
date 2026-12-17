"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from test.utils import make_elevation, make_radar

import numpy
import pytest
import xarray

from polarwind.config.meso import AzimuthalShearSettings, PreprocSettings
from polarwind.data.sweep import SweepSector
from polarwind.meso.azimuthal_shear import calculate_azimuthal_shear, preprocess_dealiased_velocity


def _make_sector(azimuths, ranges, data, resolution_azimuth: float = 1.0) -> SweepSector:
    array = xarray.DataArray(numpy.asarray(data, dtype=float),
                             dims=("azimuth", "range"),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges,
                             })
    elevation = make_elevation(range_max=max(ranges) + 0.5,
                               azimuth_max_deg=max(azimuths) + 0.5,
                               resolution_azimuth=resolution_azimuth)
    return SweepSector(prod_name="DV", radar=make_radar(), elevation=elevation, array=array, cell_id="cell1")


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


@pytest.mark.parametrize(
    "data, correction_min_size_px, expected",
    [
        pytest.param(
            [[1.0], [1.0], [2.0], [3.0], [4.0]], 3, [numpy.nan, 0.5, 1, 1, numpy.nan], id="linear_ramp_no_correction"),
        pytest.param([[0], [10], [20], [30], [40]],
                     3, [numpy.nan, 10, 10, 10, numpy.nan],
                     id="linear_derivative_at_nyquist_velocity_no_correction"),
        pytest.param([[0.0], [1.0], [2.0], [1.0], [0.0]], 3, [numpy.nan, 1, 0, -1, numpy.nan], id="peak_no_correction"),
        pytest.param([[0.0], [0.0], [0.0], [0.0], [0.0]], 3, [numpy.nan, 0, 0, 0, numpy.nan], id="constant_zero_shear"),
        pytest.param([[11.0], [11.0], [0.0], [11.0], [11.0]],
                     1, [numpy.nan, 4.5, 0, -4.5, numpy.nan],
                     id="dealiasing_correction_applied_in_both_directions"),
        pytest.param([[0.0], [11.0], [22.0], [33.0], [44.0]],
                     1, [numpy.nan, -9, -9, -9, numpy.nan],
                     id="multiple_dealiasing_corrections"),
        pytest.param([[0.0], [19.0], [41.0], [0.0], [0.0]],
                     1, [numpy.nan, 0.5, 0.5, -0.5, numpy.nan],
                     id="higher_order_dealiasing_corrections_in_both_directions"),
        pytest.param([[11.0], [11.0], [0.0], [11.0], [11.0]],
                     2, [numpy.nan, -5.5, 0, 5.5, numpy.nan],
                     id="min_size_not_reached_dealiasing_correction_not_applied"),
        pytest.param(
            [[1.0], [1.0], [numpy.nan], [3.0], [5.0]], 1, [numpy.nan] * 5, id="isolated_nan_destroys_multiple_bins")
    ],
)
def test_calculate_azimuthal_shear(data, correction_min_size_px, expected):
    """Interior bins should hold the centered azimuthal derivative, scaled by pixel size; edges are NaN."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0], ranges=[1.0], data=data)
    settings = AzimuthalShearSettings(correction_nyquist_multiple_threshold=1.0,
                                      correction_min_size_px=correction_min_size_px)

    result = calculate_azimuthal_shear(sector, settings)

    pixel_size = 1.0 * numpy.deg2rad(1.0)
    expected_array = numpy.asarray(expected).reshape(-1, 1) / pixel_size
    numpy.testing.assert_allclose(result.array.data, expected_array)


def test_calculate_azimuthal_shear_preserves_sector_metadata():
    """The resulting sector should keep the source radar/elevation/cell metadata but renamed product."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0], ranges=[10.0], data=[[0.0], [1.0], [2.0]])
    settings = AzimuthalShearSettings(correction_nyquist_multiple_threshold=1.0, correction_min_size_px=3)

    result = calculate_azimuthal_shear(sector, settings)

    assert result.prod_name == "AZ_SHEAR"
    assert result.radar == sector.radar
    assert result.elevation == sector.elevation
    assert result.cell_id == sector.cell_id
    assert result.timestamp == sector.timestamp
