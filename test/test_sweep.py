"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from datetime import datetime

import numpy
import pytest
import xarray
from pydantic import ValidationError

from m_dating.config.radar import Elevation, Radar
from m_dating.data.sweep import SweepData, SweepDataInput, SweepSector
from test.utils import make_elevation, make_radar


def _make_elevation(range_max: float = 50,
                    azimuth_max_deg: float = 360,
                    resolution_range: float = 1.0,
                    resolution_azimuth: float = 1.0) -> Elevation:
    return make_elevation(elevation_deg=0.5,
                          range_max=range_max,
                          azimuth_max_deg=azimuth_max_deg,
                          resolution_range=resolution_range,
                          resolution_azimuth=resolution_azimuth)


def _make_input(elevation: Elevation, array: numpy.ndarray, radar: Radar | None = None) -> SweepDataInput:
    return SweepDataInput(prod_name="prod",
                          timestamp=datetime(2024, 1, 1),
                          radar=radar or make_radar(),
                          elevation=elevation,
                          array=array)


def test_sweep_data_input_accepts_matching_shape():
    """A correctly shaped numeric array should be accepted and cast to float64."""

    elevation = _make_elevation(range_max=10, azimuth_max_deg=20)
    array = numpy.ones((elevation.azimuth_nbins, elevation.range_nbins), dtype=numpy.int32)

    sweep_input = _make_input(elevation, array)

    assert sweep_input.array.dtype == numpy.float64
    assert sweep_input.array.shape == (elevation.azimuth_nbins, elevation.range_nbins)


def test_sweep_data_input_rejects_non_numeric_array():
    """A non-numeric array should be rejected."""

    elevation = _make_elevation(range_max=10, azimuth_max_deg=20)
    array = numpy.full((elevation.azimuth_nbins, elevation.range_nbins), "a")

    with pytest.raises(ValidationError, match="Expected a numeric array"):
        _make_input(elevation, array)


def test_sweep_data_input_rejects_wrong_ndim():
    """A non-2D array should be rejected."""

    elevation = _make_elevation(range_max=10, azimuth_max_deg=20)
    array = numpy.ones(elevation.azimuth_nbins * elevation.range_nbins)

    with pytest.raises(ValidationError, match="Expected a 2D array"):
        _make_input(elevation, array)


def test_sweep_data_input_rejects_mismatched_shape():
    """An array whose shape does not match the elevation bins should be rejected."""

    elevation = _make_elevation(range_max=10, azimuth_max_deg=20)
    array = numpy.ones((elevation.azimuth_nbins + 1, elevation.range_nbins))

    with pytest.raises(ValidationError, match="array shape does not match"):
        _make_input(elevation, array)


def test_sweep_data_from_input_builds_coords():
    """from_input should build azimuth/range coordinates centered on each bin."""

    elevation = _make_elevation(range_max=4, azimuth_max_deg=8, resolution_range=2.0, resolution_azimuth=4.0)
    array = numpy.arange(elevation.azimuth_nbins * elevation.range_nbins).reshape(
        elevation.azimuth_nbins, elevation.range_nbins)

    sweep_input = _make_input(elevation, array)
    sweep_data = SweepData.from_input(sweep_input)

    assert isinstance(sweep_data, SweepData)
    assert sweep_data.array.dims == ("azimuth", "range")
    numpy.testing.assert_allclose(sweep_data.array.coords["azimuth"].values, [2.0, 6.0])
    numpy.testing.assert_allclose(sweep_data.array.coords["range"].values, [1.0, 3.0])
    assert sweep_data.prod_name == sweep_input.prod_name
    assert sweep_data.radar == sweep_input.radar
    assert sweep_data.elevation == sweep_input.elevation
    assert sweep_data.timestamp == sweep_input.timestamp


def _make_sector(azimuths, ranges, data, resolution_azimuth=1.0, resolution_range=1.0) -> SweepSector:
    elevation = make_elevation(range_max=max(ranges) + resolution_range / 2,
                               azimuth_max_deg=max(azimuths) + resolution_azimuth / 2,
                               resolution_range=resolution_range,
                               resolution_azimuth=resolution_azimuth)
    array = xarray.DataArray(numpy.asarray(data, dtype=float),
                             dims=("azimuth", "range"),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges,
                             })
    return SweepSector(prod_name="prod",
                       radar=make_radar(),
                       elevation=elevation,
                       array=array,
                       cell_id="cell1")


def test_sweep_sector_azimuth_bounds():
    """azimuth_min_deg/azimuth_max_deg should extend the coordinate extremes by half a bin."""

    sector = _make_sector(azimuths=[1.0, 3.0], ranges=[1.0, 3.0], data=[[0, 0], [0, 0]], resolution_azimuth=1.0)

    assert sector.azimuth_min_deg == pytest.approx(0.5)
    assert sector.azimuth_max_deg == pytest.approx(3.5)


def test_sweep_sector_range_bounds():
    """range_min/range_max should extend the coordinate extremes by half a bin."""

    sector = _make_sector(azimuths=[2.0, 6.0], ranges=[1.0, 2.0], data=[[0, 0], [0, 0]], resolution_range=0.5)

    assert sector.range_min == pytest.approx(0.75)
    assert sector.range_max == pytest.approx(2.25)


def test_sweep_sector_azimuthal_pixel_size():
    """azimuthal_pixel_size should scale range by the azimuth resolution in radians."""

    sector = _make_sector(azimuths=[2.0, 6.0],
                          ranges=[1.0, 3.0],
                          data=[[0, 0], [0, 0]],
                          resolution_azimuth=4.0)

    expected = numpy.asarray([1.0, 3.0]) * numpy.deg2rad(4.0)

    numpy.testing.assert_allclose(sector.azimuthal_pixel_size().values, expected)
