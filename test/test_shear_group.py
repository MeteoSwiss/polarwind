"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from test.utils import make_elevation, make_radar

import numpy
import pytest
import xarray

from polarwind.config.meso import (PatternVectorSettings, PatternVectorShearThreshold,
                                   ShearGroupRotationalVelocityThreshold, ShearGroupSettings, ShearGroupSizeSettings,
                                   ShearGroupVorticityThreshold)
from polarwind.data.rotation import RotationType
from polarwind.data.shear_group import ShearGroup
from polarwind.data.sweep import SweepSector
from polarwind.meso.shear_group import calculate_pattern_vector_mask, calculate_shear_groups
from polarwind.transforms import distance_on_sweep, sweep_to_cartesian


def _make_sector(azimuths, ranges, data) -> SweepSector:
    array = xarray.DataArray(numpy.asarray(data, dtype=float),
                             dims=("azimuth", "range"),
                             coords={
                                 "azimuth": azimuths,
                                 "range": ranges,
                             })
    elevation = make_elevation(range_max=max(ranges) + 0.5, azimuth_max_deg=max(azimuths) + 0.5)
    return SweepSector(prod_name="AZ_SHEAR", radar=make_radar(), elevation=elevation, array=array, cell_id="cell1")


def _make_settings(min_shear_inner: float = 5.0,
                   min_shear_near: float = 10.0,
                   min_shear_far: float = 5.0,
                   range_inner: float = 0.0,
                   range_near: float = 20_000.0,
                   range_far: float = 100_000.0,
                   min_length_px: int = 3,
                   min_length: float = 500.0) -> PatternVectorSettings:
    return PatternVectorSettings(
        min_shear=PatternVectorShearThreshold(inner=min_shear_inner,
                                              near=min_shear_near,
                                              far=min_shear_far,
                                              range_inner=range_inner,
                                              range_near=range_near,
                                              range_far=range_far),
        min_length_px=min_length_px,
        min_length=min_length,
    )


def test_calculate_pattern_vector_mask_raises_when_azimuth_not_first_dim():
    """An exception is raised if the azimuth dimension is not the first dimension of the array."""

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0], ranges=[1.0], data=[[1.0], [1.0], [1.0]])
    sector = SweepSector(prod_name=sector.prod_name,
                         radar=sector.radar,
                         elevation=sector.elevation,
                         array=sector.array.transpose("range", "azimuth"),
                         cell_id=sector.cell_id)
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

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0],
                          ranges=[range_],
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
def test_calculate_pattern_vector_mask_rejects_correctly_handles_min_length(min_length: float, selected: bool):
    """A region is selected only when meeting the minimal length"""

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
def test_calculate_pattern_vector_mask_rcorrectly_handles_min_length_px(run_length: int, selected: bool):
    """A region is selected only when meeting the minimal pixel length"""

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

    sector = _make_sector(azimuths=[1.0, 2.0, 3.0, 4.0, 5.0],
                          ranges=[10_000.0],
                          data=[[-10], [-10], [-10], [0.0], [0.0]])
    settings = _make_settings()

    cyclonic_mask = calculate_pattern_vector_mask(sector, RotationType.CYCLONIC, settings)
    anticyclonic_mask = calculate_pattern_vector_mask(sector, RotationType.ANTICYCLONIC, settings)

    assert not cyclonic_mask.data.any()
    expected = numpy.array([[True], [True], [True], [False], [False]])
    numpy.testing.assert_array_equal(anticyclonic_mask.data, expected)


def _make_mask(sector: SweepSector, data) -> xarray.DataArray:
    mask = xarray.zeros_like(sector.array, dtype=bool)
    mask.data = numpy.asarray(data, dtype=bool)
    return mask


_SHEAR_GROUP_SETTINGS_DEFAULTS = {
    "rotational_velocity_inner": 10.0,
    "rotational_velocity_near": 20.0,
    "rotational_velocity_far": 10.0,
    "vorticity_inner": 0.01,
    "vorticity_near": 0.03,
    "vorticity_far": 0.01,
    "rotation_diameter_min": 0.0,
    "rotation_diameter_max": 1e9,
    "range_length_min_px": 1,
    "length_ratio_min": 0.0,
    "length_ratio_max": 1e9,
    "pca_criterion": False,
    "range_inner": 0.0,
    "range_near": 20_000.0,
    "range_far": 100_000.0,
}


def _make_shear_group_settings(**overrides) -> ShearGroupSettings:
    p = {**_SHEAR_GROUP_SETTINGS_DEFAULTS, **overrides}
    return ShearGroupSettings(
        rotational_velocity=ShearGroupRotationalVelocityThreshold(inner=p["rotational_velocity_inner"],
                                                                  near=p["rotational_velocity_near"],
                                                                  far=p["rotational_velocity_far"],
                                                                  range_inner=p["range_inner"],
                                                                  range_near=p["range_near"],
                                                                  range_far=p["range_far"]),
        vorticity=ShearGroupVorticityThreshold(inner=p["vorticity_inner"],
                                               near=p["vorticity_near"],
                                               far=p["vorticity_far"],
                                               range_inner=p["range_inner"],
                                               range_near=p["range_near"],
                                               range_far=p["range_far"]),
        size=ShearGroupSizeSettings(rotation_diameter_min=p["rotation_diameter_min"],
                                    rotation_diameter_max=p["rotation_diameter_max"],
                                    range_length_min_px=p["range_length_min_px"],
                                    length_ratio_min=p["length_ratio_min"],
                                    length_ratio_max=p["length_ratio_max"],
                                    pca_criterion=p["pca_criterion"]),
    )


def test_calculate_shear_groups_returns_empty_list_for_empty_mask():
    """No shear groups are produced when the pattern vector mask is empty."""

    sector = _make_sector(azimuths=[0.0, 1.0, 2.0], ranges=[10_000.0], data=[[-15.0], [0.0], [15.0]])
    mask = _make_mask(sector, [[False], [False], [False]])
    settings = _make_shear_group_settings()

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert not shear_groups


# Region used to test a single passing shear group: azimuths [0, 1] at ranges [9000, 10000],
# plus azimuths [1, 2] at ranges [10000, 11000]
_PASSING_REGION_AZIMUTHS = [0.0, 1.0, 2.0]
_PASSING_REGION_RANGES = [9_000.0, 10_000.0, 11_000.0]
_PASSING_REGION_DATA = [[-15.0, -12.0, -10.0], [0.0, 5.0, 7.0], [18.0, 12.0, 17.0]]
_PASSING_REGION_MASK = [[True, True, False], [True, True, True], [False, True, True]]


def _build_single_passing_shear_group() -> tuple[SweepSector, ShearGroup]:
    """Build the single shear group produced from the passing-region fixture data."""

    sector = _make_sector(azimuths=_PASSING_REGION_AZIMUTHS, ranges=_PASSING_REGION_RANGES, data=_PASSING_REGION_DATA)
    mask = _make_mask(sector, _PASSING_REGION_MASK)
    settings = _make_shear_group_settings()

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert len(shear_groups) == 1
    return sector, shear_groups[0]


def test_calculate_shear_groups_sets_metadata():
    """The shear group metadata reflects the sector, labeled region, and rotation type."""

    sector, shear_group = _build_single_passing_shear_group()

    assert shear_group.metadata.radar_name == sector.radar.name
    assert shear_group.metadata.elevation_id == sector.elevation.id
    assert shear_group.metadata.cell_id == sector.cell_id
    assert shear_group.metadata.shear_group_id == f"{sector.radar.name}_{sector.elevation.id}_1"
    assert shear_group.metadata.rotation_type == RotationType.CYCLONIC


def test_calculate_shear_groups_sets_rotational_velocity_and_vorticity():
    """Rotational velocity, vorticity, and rotation diameter are derived from the min/max velocity pixels."""

    _, shear_group = _build_single_passing_shear_group()

    expected_rotational_velocity = (17.0 + 15.0) / 2
    assert shear_group.rotational_velocity == pytest.approx(expected_rotational_velocity)

    expected_rotation_diameter = numpy.sqrt(9_000**2 + 11_000**2 - 2 * 9_000 * 11_000 * numpy.cos(numpy.deg2rad(2.0)))
    assert shear_group.geometry.rotation_diameter == pytest.approx(expected_rotation_diameter)

    assert shear_group.vorticity == pytest.approx(4 * expected_rotational_velocity / expected_rotation_diameter)


def test_calculate_shear_groups_sets_rank_and_threshold():
    """Rank and threshold are computed from the range-dependent rotational-velocity and vorticity thresholds."""

    _, shear_group = _build_single_passing_shear_group()

    # Half way between inner and near thresholds
    expected_rotational_velocity_threshold = 15.0
    expected_vorticity_threshold = 0.02
    expected_rank = numpy.average([
        shear_group.rotational_velocity / expected_rotational_velocity_threshold - 1,
        shear_group.vorticity / expected_vorticity_threshold - 1
    ],
                                  weights=[1, 0.25]) * 5

    assert shear_group.threshold.rotational_velocity == pytest.approx(expected_rotational_velocity_threshold)
    assert shear_group.threshold.vorticity == pytest.approx(expected_vorticity_threshold)
    assert shear_group.rank == pytest.approx(expected_rank)


def _expected_range_azimuth_span_ratio(included_ranges, included_azimuths, azimuthal_pixel_size) -> float:
    span_range = included_ranges.max() - included_ranges.min()
    max_azimuth_index = numpy.argmax(included_azimuths)
    min_azimuth_index = numpy.argmin(included_azimuths)
    span_azimuth = ((included_azimuths[max_azimuth_index] - included_azimuths[min_azimuth_index]) *
                    azimuthal_pixel_size[[max_azimuth_index, min_azimuth_index]].mean())
    return span_range / span_azimuth


def test_calculate_shear_groups_sets_geometry():
    """Geometry fields are derived from the Cartesian and polar coordinates of the region's pixels."""

    sector, shear_group = _build_single_passing_shear_group()

    region_indices = numpy.asarray(_PASSING_REGION_MASK)
    range_grid, azimuth_grid = numpy.meshgrid(sector.array.range, sector.array.azimuth)
    included_ranges = range_grid[region_indices]
    included_azimuths = azimuth_grid[region_indices]
    x, y, z = sweep_to_cartesian(included_ranges, included_azimuths, sector.elevation.elevation_deg, sector.radar.x,
                                 sector.radar.y, sector.radar.height)

    assert shear_group.geometry.x == pytest.approx(x.mean())
    assert shear_group.geometry.y == pytest.approx(y.mean())
    assert shear_group.geometry.z == pytest.approx(z.mean())
    assert shear_group.geometry.range == pytest.approx(included_ranges.mean())
    assert shear_group.geometry.azimuth == pytest.approx(included_azimuths.mean())

    azimuthal_pixel_size = included_ranges * numpy.deg2rad(sector.elevation.resolution.azimuth)
    expected_area = float(azimuthal_pixel_size.sum() * sector.elevation.resolution.range)
    assert shear_group.geometry.area == pytest.approx(expected_area)

    expected_range_azimuth_span_ratio = _expected_range_azimuth_span_ratio(included_ranges, included_azimuths,
                                                                           azimuthal_pixel_size)
    assert shear_group.geometry.range_azimuth_span_ratio == pytest.approx(expected_range_azimuth_span_ratio)

    # There is a dedicated test for pca axis ratio
    assert shear_group.geometry.pca_axis_ratio >= 1.0


def test_calculate_shear_groups_pca_axis_ratio_is_one_for_symmetric_region():
    """A region whose points form a symmetric diamond around the radar has an isotropic PCA axis ratio of 1."""

    # Points at azimuths 0/90/180/270 and equal range form a diamond centered on the radar,
    # giving equal x and y variance and zero covariance between them.
    sector = _make_sector(azimuths=[0.0, 90.0, 180.0, 270.0], ranges=[1_000.0], data=[[-15.0], [0.0], [15.0], [0.0]])
    mask = _make_mask(sector, [[True], [True], [True], [True]])
    settings = _make_shear_group_settings()

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert len(shear_groups) == 1
    assert shear_groups[0].geometry.pca_axis_ratio == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "range_, rotational_velocity, selected",
    [
        pytest.param(10_000.0, 14.9, False, id="inner_range_threshold_insufficient"),
        pytest.param(10_000.0, 15.0, True, id="inner_range_threshold_sufficient"),
        pytest.param(20_000.0, 19.9, False, id="near_range_threshold_insufficient"),
        pytest.param(20_000.0, 20.0, True, id="near_range_threshold_sufficient"),
        pytest.param(60_000.0, 14.9, False, id="mid_range_threshold_insufficient"),
        pytest.param(60_000.0, 15.0, True, id="mid_range_threshold_sufficient"),
        pytest.param(100_000.0, 9.9, False, id="far_range_threshold_insufficient"),
        pytest.param(100_000.0, 10.0, True, id="far_range_threshold_sufficient"),
    ],
)
def test_calculate_shear_groups_correctly_implements_rotational_velocity_threshold(range_: float,
                                                                                   rotational_velocity: float,
                                                                                   selected: bool):
    """A region with rotational velocity below the range-dependent threshold is rejected."""

    sector = _make_sector(azimuths=[0.0, 1.0, 2.0],
                          ranges=[range_],
                          data=[[-rotational_velocity], [0.0], [rotational_velocity]])
    mask = _make_mask(sector, [[True], [True], [True]])
    # rotational_velocity_inner/near/far default to 10.0/20.0/10.0, matching the thresholds above
    settings = _make_shear_group_settings(vorticity_inner=1e-9, vorticity_near=1e-9, vorticity_far=1e-9)

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert bool(shear_groups) == selected


@pytest.mark.parametrize(
    "range_, vorticity, selected",
    [
        pytest.param(10_000.0, 0.0199, False, id="inner_range_threshold_insufficient"),
        pytest.param(10_000.0, 0.0201, True, id="inner_range_threshold_sufficient"),
        pytest.param(20_000.0, 0.0299, False, id="near_range_threshold_insufficient"),
        pytest.param(20_000.0, 0.0301, True, id="near_range_threshold_sufficient"),
        pytest.param(60_000.0, 0.0199, False, id="mid_range_threshold_insufficient"),
        pytest.param(60_000.0, 0.0201, True, id="mid_range_threshold_sufficient"),
        pytest.param(100_000.0, 0.0099, False, id="far_range_threshold_insufficient"),
        pytest.param(100_000.0, 0.0101, True, id="far_range_threshold_sufficient"),
    ],
)
def test_calculate_shear_groups_correctly_implements_vorticity_threshold(range_: float, vorticity: float,
                                                                         selected: bool):
    """A region with vorticity below/above the range-dependent threshold is rejected/accepted."""

    # Vorticity is 4 * rotational_velocity / rotation_diameter, so derive the rotational velocity
    # that produces a vorticity just above/below the threshold for this region's rotation diameter.
    rotation_diameter = distance_on_sweep(range_a=range_,
                                          azimuth_a=0.0,
                                          range_b=range_,
                                          azimuth_b=2.0,
                                          elevation_deg=0.0)
    rotational_velocity = vorticity * rotation_diameter / 4

    sector = _make_sector(azimuths=[0.0, 1.0, 2.0],
                          ranges=[range_],
                          data=[[-rotational_velocity], [0.0], [rotational_velocity]])
    mask = _make_mask(sector, [[True], [True], [True]])
    # vorticity_inner/near/far default to 0.01/0.03/0.01, matching the thresholds above
    settings = _make_shear_group_settings(rotational_velocity_inner=0.1,
                                          rotational_velocity_near=0.1,
                                          rotational_velocity_far=0.1)

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert bool(shear_groups) == selected


@pytest.mark.parametrize(
    "diameter_threshold_min, diameter_threshold_max, selected",
    [
        pytest.param(1001, 10_000, False, id="diameter_min_insufficient"),
        pytest.param(1000, 10_000, True, id="diameter_min_sufficient"),
        pytest.param(100, 999, False, id="diameter_max_too_small"),
        pytest.param(100, 1000, True, id="diameter_max_sufficiently_large"),
    ],
)
def test_calculate_shear_groups_correctly_implements_rotation_diameter_thresholds(diameter_threshold_min: float,
                                                                                  diameter_threshold_max: float,
                                                                                  selected: bool):
    """A region with a rotation diameter below/above the configured minimum is rejected/accepted."""

    sector = _make_sector(azimuths=[0.0, 1.0],
                          ranges=[10_000.0, 10_500, 11_000],
                          data=[[-20.0, 0.0, 20.0], [0.0, 0.0, 0.0]])
    mask = _make_mask(sector, [[True, True, True], [True, True, True]])
    settings = _make_shear_group_settings(rotation_diameter_min=diameter_threshold_min,
                                          rotation_diameter_max=diameter_threshold_max)

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert bool(shear_groups) == selected


@pytest.mark.parametrize(
    "range_length_min_px, selected",
    [
        pytest.param(4, False, id="range_length_min_too_large"),
        pytest.param(3, True, id="range_length_min_sufficiently_small"),
    ],
)
def test_calculate_shear_groups_correctly_implements_range_length_threshold(range_length_min_px: int, selected: bool):
    """A region spanning fewer range bins than the configured minimum is rejected, otherwise accepted."""

    sector = _make_sector(azimuths=[0.0, 1.0],
                          ranges=[10_000.0, 10_500, 11_000],
                          data=[[-20.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    mask = _make_mask(sector, [[True, True, True], [True, True, True]])
    settings = _make_shear_group_settings(range_length_min_px=range_length_min_px)

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert bool(shear_groups) == selected


# Each shape has a distinct range_azimuth_span_ratio / pca_axis_ratio pair, used below to target
# a specific bound of the axis-span/pca-ratio criterion.
# shape_1: range_azimuth_span_ratio ≃ 2.865, pca_axis_ratio ≃ 3.628
# shape_2: range_azimuth_span_ratio ≃ 0.573, pca_axis_ratio ≃ 1.372
# shape_3: range_azimuth_span_ratio ≃ 3.016, pca_axis_ratio ≃ 2.862
_AXIS_RATIO_SHAPES = {
    "shape_1": ([10_000.0, 10_100, 10_200], [[-20.0, 0.0, 1.0], [0.0, 0.0, 0.0], [20.0, 0.0,
                                                                                  20.0]], [[True, False, False],
                                                                                           [True, True, True],
                                                                                           [True, False, False]]),
    "shape_2": ([10_000.0, 10_500, 11_000], [[-20.0, 0.0, 1.0], [0.0, 0.0, 0.0], [20.0, 0.0,
                                                                                  20.0]], [[True, False, False],
                                                                                           [True, True, True],
                                                                                           [True, False, False]]),
    "shape_3": ([9_500.0, 10_000, 10_500], [[-20.0, 10.0, 10.0], [10.0, 19.0, 10.0], [10.0, 10.0,
                                                                                      20.0]], [[True, True, True],
                                                                                               [True, True, True],
                                                                                               [True, True, True]]),
}


@pytest.mark.parametrize(
    "shape, length_ratio_min, length_ratio_max, pca_criterion, selected",
    [
        pytest.param("shape_1", 0.574, 3.0, True, False, id="length_ratio_min_too_large_for_span_ratio"),
        pytest.param("shape_1", 0.572, 3.0, False, True, id="length_ratio_min_small_enough"),
        pytest.param("shape_2", 0.3, 3.627, True, False, id="length_ratio_max_too_small_for_pca_axis_ratio"),
        pytest.param("shape_2", 0.3, 3.627, False, True, id="pca_criterion_disabled"),
        pytest.param("shape_2", 0.3, 3.629, True, True, id="length_ratio_max_large_enough"),
        pytest.param("shape_3", 0.3, 3.01, True, False, id="length_ratio_max_too_small_for_range_azimuth_span_ratio"),
        pytest.param("shape_3", 0.3, 3.02, True, True, id="length_ratio_max_large_enough"),
    ],
)
def test_calculate_shear_groups_correctly_implements_axis_span_and_pca_ratio_criterion(
        shape: str, length_ratio_min: float, length_ratio_max: float, pca_criterion: bool, selected: bool):
    """A region with an axis ratio below/above the configured minimum is rejected/accepted."""

    ranges, data, mask_data = _AXIS_RATIO_SHAPES[shape]
    sector = _make_sector(azimuths=[0.0, 1.0, 2.0], ranges=ranges, data=data)
    mask = _make_mask(sector, mask_data)
    settings = _make_shear_group_settings(length_ratio_min=length_ratio_min,
                                          length_ratio_max=length_ratio_max,
                                          pca_criterion=pca_criterion)

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.CYCLONIC)

    assert bool(shear_groups) == selected


def test_calculate_shear_groups_returns_one_group_per_disjoint_region():
    """Each disjoint region of the mask produces a separate shear group."""

    sector = _make_sector(azimuths=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                          ranges=[10_000.0],
                          data=[[-10.0], [0.0], [10.0], [0.0], [-8.0], [0.0], [8.0]])
    mask = _make_mask(sector, [[True], [True], [True], [False], [True], [True], [True]])
    settings = _make_shear_group_settings(rotational_velocity_inner=1.0,
                                          rotational_velocity_near=1.0,
                                          rotational_velocity_far=1.0)

    shear_groups = calculate_shear_groups(sector, mask, settings, RotationType.ANTICYCLONIC)

    assert len(shear_groups) == 2
    shear_group_ids = {shear_group.metadata.shear_group_id for shear_group in shear_groups}
    assert shear_group_ids == {
        f"{sector.radar.name}_{sector.elevation.id}_1", f"{sector.radar.name}_{sector.elevation.id}_2"
    }
    assert all(shear_group.metadata.rotation_type == RotationType.ANTICYCLONIC for shear_group in shear_groups)
