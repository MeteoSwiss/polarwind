"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from datetime import datetime

from test.utils import make_elevation as _make_elevation

import numpy
import pytest
import xarray

from polarwind.config.cell import CellPolygon
from polarwind.config.radar import Radar
from polarwind.data.sweep import SweepData, SweepSector
from polarwind.transforms import (apply_sweep_mask, cartesian_to_sweep, cell_mask_to_sweep, distance_on_sweep,
                                  make_cell_mask, sweep_to_cartesian)


def _make_polygon(x: list[float], y: list[float], cell_id: str = "cell1") -> CellPolygon:
    return CellPolygon(id=cell_id, timestamp=datetime.now(), x=x, y=y)


def _make_sweep_data(azimuths, ranges, data, radar=None, elevation=None, prod_name="prod", timestamp=None):
    array = xarray.DataArray(numpy.asarray(data, dtype=float),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges
                             },
                             dims=["azimuth", "range"])
    return SweepData(prod_name=prod_name,
                     timestamp=timestamp or datetime.now(),
                     radar=radar or Radar(name="r1", x=0.0, y=0.0, height=0.0),
                     elevation=elevation or _make_elevation(),
                     array=array)


def _make_sweep_sector_mask(azimuths, ranges, mask_data, cell_id="cell1", radar=None, elevation=None):
    array = xarray.DataArray(numpy.asarray(mask_data, dtype=bool),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges
                             },
                             dims=["azimuth", "range"])
    return SweepSector(prod_name="cellmask",
                       radar=radar or Radar(name="r1", x=0.0, y=0.0, height=0.0),
                       elevation=elevation or _make_elevation(),
                       array=array,
                       cell_id=cell_id)


def _cartesian_distance(range_a, azimuth_a, range_b, azimuth_b, elevation_deg):
    x_a, y_a, z_a = sweep_to_cartesian(range_a, azimuth_a, elevation_deg)
    x_b, y_b, z_b = sweep_to_cartesian(range_b, azimuth_b, elevation_deg)
    return float(numpy.sqrt((x_b - x_a)**2 + (y_b - y_a)**2 + (z_b - z_a)**2))


@pytest.mark.parametrize("polygon_x, polygon_y, resolution, expected_x, expected_y, expected_data", [
    pytest.param([0.5, 2.5, 2.5, 0], [0.5, 0.5, 2.5, 2.5],
                 1.0, [0.5, 1.5, 2.5], [2.5, 1.5, 0.5],
                 numpy.ones((3, 3), dtype=bool),
                 id="square"),
    pytest.param([1, 5, 1], [1, 1, 5],
                 2.0, [1.0, 3.0, 5.0], [5.0, 3.0, 1.0],
                 numpy.array([
                     [True, False, False],
                     [True, True, False],
                     [True, True, True],
                 ]),
                 id="triangle"),
])
def test_make_cell_mask_shapes(polygon_x, polygon_y, resolution, expected_x, expected_y, expected_data):
    """The mask grid and rasterized data should match the polygon shape and resolution."""

    cell_polygon = _make_polygon(polygon_x, polygon_y)

    cell_mask = make_cell_mask(cell_polygon, resolution=resolution)

    assert cell_mask.id == "cell1"
    assert cell_mask.resolution == resolution
    numpy.testing.assert_allclose(cell_mask.array.x.values, expected_x)
    numpy.testing.assert_allclose(cell_mask.array.y.values, expected_y)
    numpy.testing.assert_array_equal(cell_mask.array.data, expected_data)


@pytest.mark.parametrize("dilate_px", [pytest.param(1, id="1 px dilation"), pytest.param(3, id="3 px dilation")])
def test_make_cell_mask_dilation(dilate_px):
    """Dilating the mask should pad the grid and grow the True region."""

    cell_polygon = _make_polygon([0.5, 2.5, 2.5, 0.5], [0.5, 0.5, 2.5, 2.5])

    cell_mask = make_cell_mask(cell_polygon, resolution=1.0, dilate_px=dilate_px)

    # Test coordinates
    expected_coords = numpy.arange(0.5 - dilate_px, 3.5 + dilate_px, 1)
    numpy.testing.assert_allclose(cell_mask.array.x.values, expected_coords)
    numpy.testing.assert_allclose(cell_mask.array.y.values, expected_coords[::-1])

    # Test boundaries
    assert cell_mask.left_boundary == 0.0 - dilate_px
    assert cell_mask.right_boundary == 3.0 + dilate_px
    assert cell_mask.bottom_boundary == 0.0 - dilate_px
    assert cell_mask.top_boundary == 3.0 + dilate_px

    # Test actual mask
    assert numpy.all(cell_mask.array.data)


def test_make_cell_mask_grid_aligned_to_resolution_multiples():
    """Grid boundaries are aligned to multiples of the resolution, regardless of polygon offset."""

    cell_polygon = _make_polygon([0.3, 2.3, 2.3, 0.3], [0.7, 0.7, 2.7, 2.7])

    cell_mask = make_cell_mask(cell_polygon, resolution=1.0)

    assert cell_mask.left_boundary % 1.0 == 0
    assert cell_mask.bottom_boundary % 1.0 == 0


@pytest.mark.parametrize("elevation_deg",
                         [pytest.param(0.0, id="elevation 0 deg"),
                          pytest.param(45.0, id="elevation 45 deg")])
def test_cell_mask_to_sweep_projects_rectangular_mask(elevation_deg):
    """The cell mask should be projected onto the sweep grid, preserving the masked region.
    The cell mask is rectangular both in cartesian and in polar coordinates"""

    # given
    radar = Radar(name="r1", x=-4.5, y=1.5, height=0.0)
    elevation = _make_elevation(elevation_deg)
    _az_res = elevation.resolution.azimuth
    _rg_res = elevation.resolution.range

    # when
    cell_polygon = _make_polygon([0.5, 2.5, 2.5, 0], [0.5, 0.5, 2.5, 2.5])
    cell_mask = make_cell_mask(cell_polygon, resolution=1.0)
    sector = cell_mask_to_sweep(cell_mask, radar, elevation, max_allowed_range=50)

    # then
    _dy = 1
    _dx_min = 5
    _dx_max = 7

    assert sector.cell_id == "cell1"
    assert sector.prod_name == "cellmask"

    assert sector.azimuth_min_deg == (90 - numpy.rad2deg(numpy.arctan2(_dy, _dx_min))) // _az_res
    assert sector.azimuth_max_deg == (90 - numpy.rad2deg(numpy.arctan2(-_dy, _dx_min))) // _az_res + _az_res

    assert sector.range_min == (_dx_min / numpy.cos(numpy.deg2rad(elevation_deg))) // _rg_res
    assert sector.range_max == (numpy.sqrt(_dx_max**2 + _dy * 2) /
                                numpy.cos(numpy.deg2rad(elevation_deg))) // _rg_res + _rg_res

    _expected_ranges = numpy.arange(sector.range_min + _rg_res / 2, sector.range_max, _rg_res)
    _expected_azimuths = numpy.arange(sector.azimuth_min_deg + _az_res / 2, sector.azimuth_max_deg, _az_res)
    numpy.testing.assert_allclose(sector.array.range.values, _expected_ranges)
    numpy.testing.assert_allclose(sector.array.azimuth.values, _expected_azimuths)

    assert numpy.all(sector.array.data)


def test_cell_mask_to_sweep_projects_not_rectangular_mask():
    """The cell mask should be projected onto the sweep grid, preserving the masked region.
    The cell mask is rectangular in cartesian coordinates, but not in polar ones.
    The radar is close to the cartesian rectangle, which is elongated in the x-direction"""

    # given
    radar = Radar(name="r1", x=-4.5, y=1.5, height=0.0)
    elevation = _make_elevation()
    _az_res = elevation.resolution.azimuth
    _rg_res = elevation.resolution.range

    # when
    cell_polygon = _make_polygon([0.5, 10.5, 10.5, 0], [0.5, 0.5, 2.5, 2.5])
    cell_mask = make_cell_mask(cell_polygon, resolution=1.0)
    sector = cell_mask_to_sweep(cell_mask, radar, elevation, max_allowed_range=50)

    # then
    _dy = 1
    _dx_min = 5
    _dx_max = 15

    assert sector.cell_id == "cell1"
    assert sector.prod_name == "cellmask"

    assert sector.azimuth_min_deg == (90 - numpy.rad2deg(numpy.arctan2(_dy, _dx_min))) // _az_res
    assert sector.azimuth_max_deg == (90 - numpy.rad2deg(numpy.arctan2(-_dy, _dx_min))) // _az_res + _az_res

    assert sector.range_min == _dx_min
    assert sector.range_max == numpy.sqrt(_dx_max**2 + _dy * 2) // _rg_res + _rg_res

    _expected_ranges = numpy.arange(sector.range_min + _rg_res / 2, sector.range_max, _rg_res)
    _expected_azimuths = numpy.arange(sector.azimuth_min_deg + _az_res / 2, sector.azimuth_max_deg, _az_res)
    numpy.testing.assert_allclose(sector.array.range.values, _expected_ranges)
    numpy.testing.assert_allclose(sector.array.azimuth.values, _expected_azimuths)

    # At the closest range, mask covers all azimuths
    assert numpy.all(sector.array.sel(range=sector.array.range.min()))

    # At the furthest range, the mask covers only central azimuths
    _min_masked_azimuth_far_range = (90 - numpy.rad2deg(numpy.arctan2(_dy + 0.5, _dx_max))) // _az_res + _az_res / 2
    _max_masked_azimuth_far_range = (90 - numpy.rad2deg(numpy.arctan2(-_dy - 0.5, _dx_max))) // _az_res + _az_res / 2

    # Masked for central azimuths
    numpy.all(
        sector.array.sel(range=sector.array.range.max(),
                         azimuth=slice(_min_masked_azimuth_far_range, _max_masked_azimuth_far_range)))

    # Unmasked for azimuths closer the the borders
    numpy.all(~sector.array.sel(range=sector.array.range.max(),
                                azimuth=slice(sector.array.azimuth.min(), _min_masked_azimuth_far_range - _az_res)))
    numpy.all(~sector.array.sel(range=sector.array.range.max(),
                                azimuth=slice(_max_masked_azimuth_far_range + _az_res, sector.array.azimuth.max())))


def test_cell_mask_to_sweep_out_of_range_returns_empty_sector():
    """When the mask is beyond max_allowed_range, an empty sector should be returned."""

    cell_polygon = _make_polygon([0.5, 2.5, 2.5, 0], [0.5, 0.5, 2.5, 2.5])
    cell_mask = make_cell_mask(cell_polygon, resolution=1.0)
    radar = Radar(name="r1", x=0.0, y=-10.0, height=0.0)
    elevation = _make_elevation()

    sector = cell_mask_to_sweep(cell_mask, radar, elevation, max_allowed_range=5)

    assert sector.array.shape == (0, 0)
    assert sector.cell_id == "cell1"


def test_apply_sweep_mask_cuts_coordinate_span_and_sets_masked_values_to_nan():
    """Mask cuts array to mask given coordinate span;
    then, values outside the mask should be set to NaN,
    masked-in values preserved."""

    # given
    azimuths = [0.5, 1.5, 2.5, 3.5, 4.5]
    ranges = [5, 10, 15, 20]
    sweep_data = _make_sweep_data(azimuths, ranges, [[1, 2, 3, 4]] * 5)

    # when
    cell_azimuths = [1.5, 2.5, 3.5]
    cell_ranges = [10, 15]
    cell_mask = _make_sweep_sector_mask(cell_azimuths, cell_ranges, [[True, False], [False, True], [False, False]])

    # then
    result = apply_sweep_mask(sweep_data, cell_mask)
    expected = numpy.array([[2.0, numpy.nan], [numpy.nan, 3.0], [numpy.nan, numpy.nan]])
    numpy.testing.assert_array_equal(result.array.data, expected)


def test_apply_sweep_mask_reindexes_to_mask_grid():
    """Sweep data should be reindexed onto the mask's azimuth/range grid, filling gaps with NaN."""

    # given
    azimuths = [1.5, 2.5]
    ranges = [10, 15]
    sweep_data = _make_sweep_data(azimuths, ranges, [[1, 2], [3, 4]])

    # when
    # cell mask contains azimuth 100 and range 100 which are not present in sweep_data
    cell_azimuths = [2.5, 100]
    cell_ranges = [10, 15, 100]
    cell_mask = _make_sweep_sector_mask(cell_azimuths, cell_ranges, [[True, True, True]] * 2)

    # then
    result = apply_sweep_mask(sweep_data, cell_mask)
    expected = numpy.array([[3.0, 4.0, numpy.nan], [numpy.nan, numpy.nan, numpy.nan]])
    numpy.testing.assert_array_equal(result.array.data, expected)


def test_apply_sweep_mask_preserves_metadata():
    """The resulting sector should carry over the sweep data's metadata and the mask's cell id."""

    azimuths = [1.0, 2.0]
    ranges = [10.0, 20.0]

    radar = Radar(name="r2", x=1.0, y=2.0, height=3.0)
    elevation = _make_elevation()
    timestamp = datetime(2024, 1, 1)

    sweep_data = _make_sweep_data(azimuths,
                                  ranges, [[1.0, 2.0], [3.0, 4.0]],
                                  radar=radar,
                                  elevation=elevation,
                                  prod_name="myprod",
                                  timestamp=timestamp)
    cell_mask = _make_sweep_sector_mask(azimuths, ranges, [[True, True], [True, True]], cell_id="cell42")

    result = apply_sweep_mask(sweep_data, cell_mask)

    assert result.prod_name == "myprod"
    assert result.radar == radar
    assert result.elevation == elevation
    assert result.timestamp == timestamp
    assert result.cell_id == "cell42"


@pytest.mark.parametrize("range_a, azimuth_a, range_b, azimuth_b, elevation_deg, expected", [
    pytest.param(10.0, 45.0, 10.0, 45.0, 0.0, 0.0, id="same point is zero"),
    pytest.param(5.0, 90.0, 15.0, 90.0, 0.0, 10.0, id="same azimuth equals range difference"),
    pytest.param(10.0, 0.0, 10.0, 180.0, 0.0, 20.0, id="opposite azimuths at zero elevation"),
    pytest.param(10.0, 0.0, 10.0, 90.0, 0.0, 10.0 * numpy.sqrt(2), id="perpendicular azimuths"),
    pytest.param(12.0,
                 30.0,
                 8.0,
                 200.0,
                 15.0,
                 _cartesian_distance(12.0, 30.0, 8.0, 200.0, 15.0),
                 id="matches cartesian conversion"),
])
def test_distance_on_sweep(range_a, azimuth_a, range_b, azimuth_b, elevation_deg, expected):
    """Distance between two points on a sweep should match the expected Euclidean distance."""

    distance = distance_on_sweep(range_a=range_a,
                                 azimuth_a=azimuth_a,
                                 range_b=range_b,
                                 azimuth_b=azimuth_b,
                                 elevation_deg=elevation_deg)

    assert distance == pytest.approx(expected)


@pytest.mark.parametrize("range_, azimuth, elevation_deg, expected_x, expected_y, expected_z", [
    pytest.param(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, id="zero range is origin"),
    pytest.param(10.0, 0.0, 0.0, 0.0, 10.0, 0.0, id="azimuth 0 points north (+y)"),
    pytest.param(10.0, 90.0, 0.0, 10.0, 0.0, 0.0, id="azimuth 90 points east (+x)"),
    pytest.param(10.0, 180.0, 0.0, 0.0, -10.0, 0.0, id="azimuth 180 points south (-y)"),
    pytest.param(10.0, 270.0, 0.0, -10.0, 0.0, 0.0, id="azimuth 270 points west (-x)"),
    pytest.param(10.0,
                 0.0,
                 45.0,
                 0.0,
                 10.0 * numpy.cos(numpy.deg2rad(45.0)),
                 10.0 * numpy.sin(numpy.deg2rad(45.0)),
                 id="elevation 45 splits horizontal and vertical components"),
    pytest.param(10.0,
                 30.0,
                 40.0,
                 10.0 * numpy.sin(numpy.deg2rad(30.0)) * numpy.cos(numpy.deg2rad(40.0)),
                 10.0 * numpy.cos(numpy.deg2rad(30.0)) * numpy.cos(numpy.deg2rad(40.0)),
                 10.0 * numpy.sin(numpy.deg2rad(40.0)),
                 id="elevation 40 azimuth 30"),
])
def test_sweep_to_cartesian(range_, azimuth, elevation_deg, expected_x, expected_y, expected_z):
    """Polar coordinates should convert to the expected Cartesian axes."""

    x, y, z = sweep_to_cartesian(range_, azimuth, elevation_deg)

    assert x == pytest.approx(expected_x, abs=1e-9)
    assert y == pytest.approx(expected_y, abs=1e-9)
    assert z == pytest.approx(expected_z, abs=1e-9)


def test_sweep_to_cartesian_applies_origin_offset():
    """The origin offset should be added to the converted coordinates."""

    x, y, z = sweep_to_cartesian(range_=10.0, azimuth=90.0, elevation_deg=0.0, x0=1.0, y0=2.0, z0=3.0)

    assert x == pytest.approx(11.0)
    assert y == pytest.approx(2.0)
    assert z == pytest.approx(3.0)


def test_sweep_to_cartesian_accepts_arrays():
    """Array inputs should be converted element-wise."""

    ranges = numpy.array([10.0, 10.0])
    azimuths = numpy.array([0.0, 90.0])

    x, y, z = sweep_to_cartesian(ranges, azimuths, elevation_deg=0.0)

    numpy.testing.assert_allclose(x, [0.0, 10.0], atol=1e-9)
    numpy.testing.assert_allclose(y, [10.0, 0.0], atol=1e-9)
    numpy.testing.assert_allclose(z, [0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("x, y, elevation_deg, expected_range, expected_azimuth", [
    pytest.param(0.0, 10.0, 0.0, 10.0, 0.0, id="+y is azimuth 0"),
    pytest.param(10.0, 0.0, 0.0, 10.0, 90.0, id="+x is azimuth 90"),
    pytest.param(0.0, -10.0, 0.0, 10.0, 180.0, id="-y is azimuth 180"),
    pytest.param(-10.0, 0.0, 0.0, 10.0, 270.0, id="-x is azimuth 270"),
    pytest.param(0.0, 0.0, 0.0, 0.0, 0.0, id="origin has zero range"),
    pytest.param(0.0, 10.0, 45.0, 10.0 / numpy.cos(numpy.deg2rad(45.0)), 0.0, id="elevation increases range"),
    pytest.param(3.0,
                 4.0,
                 30.0,
                 5.0 / numpy.cos(numpy.deg2rad(30.0)),
                 numpy.rad2deg(numpy.arctan2(3.0, 4.0)),
                 id="mixed x and y with elevation"),
])
def test_cartesian_to_sweep(x, y, elevation_deg, expected_range, expected_azimuth):
    """Cartesian coordinates should convert to the expected polar range and azimuth."""

    range_, azimuth = cartesian_to_sweep(numpy.asarray(x), numpy.asarray(y), elevation_deg)

    assert range_ == pytest.approx(expected_range, abs=1e-9)
    assert azimuth == pytest.approx(expected_azimuth, abs=1e-9)


def test_cartesian_to_sweep_applies_origin_offset():
    """The origin offset should be subtracted before converting to polar coordinates."""

    range_, azimuth = cartesian_to_sweep(x=numpy.asarray(11.0), y=numpy.asarray(2.0), elevation_deg=0.0, x0=1.0, y0=2.0)

    assert range_ == pytest.approx(10.0)
    assert azimuth == pytest.approx(90.0)


def test_cartesian_to_sweep_accepts_arrays():
    """Array inputs should be converted element-wise."""

    x = numpy.array([0.0, 10.0])
    y = numpy.array([10.0, 0.0])

    range_, azimuth = cartesian_to_sweep(x, y, elevation_deg=0.0)

    numpy.testing.assert_allclose(range_, [10.0, 10.0], atol=1e-9)
    numpy.testing.assert_allclose(azimuth, [0.0, 90.0], atol=1e-9)


def test_cartesian_to_sweep_is_inverse_of_sweep_to_cartesian():
    """Round-tripping through sweep_to_cartesian and back should recover the original range/azimuth."""

    range_in, azimuth_in, elevation_deg = 12.0, 233.0, 20.0

    x, y, _ = sweep_to_cartesian(range_in, azimuth_in, elevation_deg)
    range_out, azimuth_out = cartesian_to_sweep(numpy.asarray(x), numpy.asarray(y), elevation_deg)

    assert range_out == pytest.approx(range_in)
    assert azimuth_out == pytest.approx(azimuth_in)
