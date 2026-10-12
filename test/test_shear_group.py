"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import numpy
import pytest
import xarray

from m_dating.config.meso import PatternVectorSettings, PatternVectorShearThreshold
from m_dating.data.rotation import RotationType
from m_dating.data.sweep import SweepSector
from m_dating.meso.shear_group import calculate_pattern_vector_mask
from test.utils import make_elevation, make_radar


def _make_sector(azimuths, ranges, data) -> SweepSector:
    array = xarray.DataArray(numpy.asarray(data, dtype=float),
                             dims=("azimuth", "range"),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges,
                             })
    elevation = make_elevation(range_max=max(ranges) + 0.5, azimuth_max_deg=max(azimuths) + 0.5)
    return SweepSector(prod_name="AZ_SHEAR", radar=make_radar(), elevation=elevation, array=array, cell_id="cell1")


def _make_settings(min_shear_inner: float = 5.0, min_shear_near: float = 10.0, min_shear_far: float = 5.0,
                   range_near: float = 20_000.0, range_far: float = 100_000.0, min_length_px: int = 3,
                   min_length: float = 500.0) -> PatternVectorSettings:
    return PatternVectorSettings(
        min_shear=PatternVectorShearThreshold(inner=min_shear_inner, near=min_shear_near, far=min_shear_far,
                                              range_near=range_near, range_far=range_far),
        min_length_px=min_length_px,
        min_length=min_length,
    )


def test_calculate_pattern_vector_mask_raises_when_azimuth_not_first_dim():
    """An exception is raised if the azimuth dimension is not the first dimension of the array."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0], ranges=[1.0], data=[[1.0], [1.0], [1.0]])
    sector = SweepSector(prod_name=sector.prod_name, radar=sector.radar, elevation=sector.elevation,
                         array=sector.array.transpose("range", "azimuth"), cell_id=sector.cell_id)
    settings = _make_settings()

    with pytest.raises(ValueError, match="Azimuth dimension must be the first dimension"):
        calculate_pattern_vector_mask(sector, RotationType.CYCLONIC, settings)


@pytest.mark.parametrize(
    "range_, shear_value, selected",
    [
        pytest.param(10_000.0, 7.4, False, id="inner_range_threshold_insufficient"),
        pytest.param(10_000.0, 7.5, True, id="inner_range_threshold_sufficient"),
        pytest.param(20_000.0, 9.9, False, id="near_range_threshold_insufficient"),
        pytest.param(20_000.0, 10.0, True, id="near_range_threshold_sufficient"),
        pytest.param(60_000.0, 7.4, False, id="mid_range_threshold_insufficient"),
        pytest.param(60_000.0, 7.5, True, id="mid_range_threshold_sufficient"),
        pytest.param(100_000.0, 4.9, False, id="far_range_threshold_insufficient"),
        pytest.param(100_000.0, 5.0, True, id="far_range_threshold_sufficient"),
    ],
)
def test_calculate_pattern_vector_mask_range_dependent_shear_thresholds(range_: float, shear_value: float,
                                                                        selected: bool):
    """A contiguous run of pixels is selected only if its shear value meets the range-dependent threshold."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0], ranges=[range_],
                          data=[[shear_value], [shear_value], [shear_value], [0.0], [0.0]])
    settings = _make_settings()

    mask = calculate_pattern_vector_mask(sector, RotationType.CYCLONIC, settings)

    if selected:
        expected = numpy.array([[True], [True], [True], [False], [False]])
        numpy.testing.assert_array_equal(mask.data, expected)
    else:
        assert not mask.data.any()


@pytest.mark.parametrize(
    "min_length, selected",
    [
        # Azimuthal pixel size at range=10 km with 1° resolution is approx 174.5 m
        pytest.param(524.0, False, id="below_min_length"),
        pytest.param(523.0, True, id="above_min_length"),
    ],
)
def test_calculate_pattern_vector_mask_rejects_region_shorter_than_min_length(min_length: float,
                                                                              selected: bool):
    """A region meeting the minimum pixel length but not the minimum physical length is rejected."""

    data = [[10.0], [10.0], [10.0], [0.0], [0.0]]
    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0], ranges=[10_000.0], data=data)
    settings = _make_settings(min_length_px=3, min_length=min_length)

    mask = calculate_pattern_vector_mask(sector, RotationType.CYCLONIC, settings)

    if selected:
        expected = numpy.array([[True], [True], [True], [False], [False]])
        numpy.testing.assert_array_equal(mask.data, expected)
    else:
        assert not mask.data.any()


@pytest.mark.parametrize(
    "run_length, selected",
    [
        pytest.param(2, False, id="below_min_length_px"),
        pytest.param(3, True, id="at_min_length_px"),
    ],
)
def test_calculate_pattern_vector_mask_rejects_region_shorter_than_min_length_px(run_length: int, selected: bool):
    """A region meeting the minimum physical length but not the minimum pixel length is rejected."""

    data = [[10.0]] * run_length + [[0.0]] * (5 - run_length)
    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0], ranges=[10_000.0], data=data)
    settings = _make_settings(min_length_px=3, min_length=0.0)

    mask = calculate_pattern_vector_mask(sector, RotationType.CYCLONIC, settings)

    if selected:
        expected = numpy.array([[True]] * run_length + [[False]] * (5 - run_length))
        numpy.testing.assert_array_equal(mask.data, expected)
    else:
        assert not mask.data.any()


def test_calculate_pattern_vector_mask_uses_sign_for_rotation_type():
    """Cyclonic rotation selects positive shear, anticyclonic selects negative shear of equal magnitude."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0], ranges=[10_000.0],
                          data=[[-10], [-10], [-10], [0.0], [0.0]])
    settings = _make_settings()

    cyclonic_mask = calculate_pattern_vector_mask(sector, RotationType.CYCLONIC, settings)
    anticyclonic_mask = calculate_pattern_vector_mask(sector, RotationType.ANTICYCLONIC, settings)

    assert not cyclonic_mask.data.any()
    expected = numpy.array([[True], [True], [True], [False], [False]])
    numpy.testing.assert_array_equal(anticyclonic_mask.data, expected)
