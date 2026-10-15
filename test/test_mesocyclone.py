"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from datetime import datetime

import pytest

from m_dating.config.meso import (
    MesoDetectionSettings,
    MesoObjectSettings,
    SecondRadarCriterion,
    VerticalDepthThreshold,
)
from m_dating.data.rotation import RotationType
from m_dating.data.shear_group import (
    ShearGroup,
    ShearGroupGeometry,
    ShearGroupMetadata,
    ShearGroupPool,
    ShearGroupThreshold,
)
from m_dating.data.mesocyclone import MesoObject
from m_dating.meso.mesocyclone import extract_meso_objects

TIMESTAMP = datetime(2024, 5, 1, 12, 0, 0)


def _make_shear_group(radar_name: str = "radar_1",
                      elevation_id: int = 1,
                      cell_id: str = "cell_1",
                      shear_group_id: str = "sg_1",
                      rotation_type: RotationType = RotationType.CYCLONIC,
                      timestamp: datetime = TIMESTAMP,
                      x: float = 10.0,
                      y: float = 20.0,
                      z: float = 1000.0,
                      range_: float = 30_000.0,
                      azimuth: float = 10.0,
                      area: float = 8.0,
                      range_azimuth_span_ratio: float = 1.2,
                      pca_axis_ratio: float = 1.5,
                      rotation_diameter: float = 2_000.0,
                      rotational_velocity: float = 12.0,
                      vorticity: float = 0.012,
                      rank: float = 0.8,
                      rotational_velocity_threshold: float = 10.0,
                      vorticity_threshold: float = 0.01) -> ShearGroup:
    return ShearGroup(
        metadata=ShearGroupMetadata(radar_name=radar_name,
                                    elevation_id=elevation_id,
                                    cell_id=cell_id,
                                    shear_group_id=shear_group_id,
                                    rotation_type=rotation_type,
                                    timestamp=timestamp),
        rotational_velocity=rotational_velocity,
        vorticity=vorticity,
        rank=rank,
        threshold=ShearGroupThreshold(rotational_velocity=rotational_velocity_threshold, vorticity=vorticity_threshold),
        geometry=ShearGroupGeometry(x=x,
                                    y=y,
                                    z=z,
                                    range=range_,
                                    azimuth=azimuth,
                                    area=area,
                                    range_azimuth_span_ratio=range_azimuth_span_ratio,
                                    pca_axis_ratio=pca_axis_ratio,
                                    rotation_diameter=rotation_diameter),
    )


def _make_detection_settings(near_second_radar_required: bool = True,
                             range_near: float = 20_000.0,
                             range_far: float = 100_000.0,
                             vertical_inner: float = 0.0,
                             vertical_near: float = 3_000.0,
                             vertical_far: float = 1_000.0) -> MesoDetectionSettings:
    return MesoDetectionSettings(
        second_radar_criterion=SecondRadarCriterion(near=near_second_radar_required,
                                                    range_near=range_near,
                                                    range_far=range_far),
        vertical_size_threshold=VerticalDepthThreshold(inner=vertical_inner,
                                                       near=vertical_near,
                                                       far=vertical_far,
                                                       range_near=range_near,
                                                       range_far=range_far),
    )


def _make_object_settings(shear_group_percentiles: list[float] = [50]) -> MesoObjectSettings:
    return MesoObjectSettings(shear_group_percentiles=shear_group_percentiles)


def _assert_meso_object(meso_object: MesoObject,
                        *,
                        cell_id: str,
                        rotation_type: RotationType,
                        n_radars: int,
                        radars: set[str],
                        n_groups: int,
                        zmin: float,
                        zmax: float,
                        vertical_depth: float,
                        range_min: float,
                        range_max: float,
                        representative_percentiles: set[int],
                        representative_shear_group_ids: set[str],
                        rotational_velocity_mean: float,
                        vorticity_mean: float,
                        rank_mean: float,
                        area_mean: float,
                        rotation_diameter_mean: float,
                        x: float,
                        y: float,
                        rotational_velocity_perc: dict = {},
                        vorticity_perc: dict = {},
                        rank_perc: dict = {}) -> None:
    assert meso_object.timestamp == TIMESTAMP
    assert meso_object.cell_id == cell_id
    assert meso_object.rotation_type == rotation_type
    assert meso_object.n_radars == n_radars
    assert set(meso_object.radars) == radars
    assert meso_object.n_groups == n_groups
    assert meso_object.geometry.zmin == zmin
    assert meso_object.geometry.zmax == zmax
    assert meso_object.geometry.vertical_depth == vertical_depth
    assert meso_object.range_min == range_min
    assert meso_object.range_max == range_max
    assert set(meso_object.representatives.keys()) == representative_percentiles
    for percentile in representative_percentiles:
        assert meso_object.representatives[percentile].shear_group_id in representative_shear_group_ids

    assert meso_object.rotational_velocity_mean == pytest.approx(rotational_velocity_mean)
    for perc, rotational_velocity in rotational_velocity_perc.items():
        assert meso_object.rotational_velocity_percentile[perc] == pytest.approx(rotational_velocity)
    assert meso_object.vorticity_mean == pytest.approx(vorticity_mean)
    for perc, vorticity in vorticity_perc.items():
        assert meso_object.vorticity_percentile[perc] == pytest.approx(vorticity)
    assert meso_object.rank_mean == pytest.approx(rank_mean)
    for perc, rank in rank_perc.items():
        assert meso_object.rank_percentile[perc] == pytest.approx(rank)
    assert meso_object.geometry.area_mean == pytest.approx(area_mean)
    assert meso_object.geometry.rotation_diameter_mean == pytest.approx(rotation_diameter_mean)
    assert meso_object.geometry.x == pytest.approx(x)
    assert meso_object.geometry.y == pytest.approx(y)


def _assert_representative_matches_shear_group(representative, shear_group: ShearGroup) -> None:
    assert representative.shear_group_id == shear_group.metadata.shear_group_id
    assert representative.rotational_velocity == pytest.approx(shear_group.rotational_velocity)
    assert representative.vorticity == pytest.approx(shear_group.vorticity)
    assert representative.area == pytest.approx(shear_group.geometry.area)
    assert representative.rank == pytest.approx(shear_group.rank)


def test_extract_meso_objects_builds_object_for_confirmed_candidate():
    """A candidate with three radars and sufficient vertical depth is confirmed and built into a MesoObject."""

    shear_groups = [
        _make_shear_group(radar_name="radar_1",
                          shear_group_id="sg_1",
                          x=10.0,
                          y=20.0,
                          area=11.0,
                          rotation_diameter=1_000.0,
                          z=1000.0,
                          range_=30_000.0,
                          rotational_velocity=12.0,
                          vorticity=0.012,
                          rank=0.5),
        _make_shear_group(radar_name="radar_2",
                          shear_group_id="sg_2",
                          x=12.0,
                          y=22.0,
                          area=3.0,
                          rotation_diameter=4_500.0,
                          z=5000.0,
                          range_=35_000.0,
                          rotational_velocity=16.0,
                          vorticity=0.016,
                          rank=0.5),
        _make_shear_group(radar_name="radar_3",
                          shear_group_id="sg_3",
                          x=12.0,
                          y=22.0,
                          area=7.0,
                          rotation_diameter=3_500.0,
                          z=8000.0,
                          range_=60_000.0,
                          rotational_velocity=20.0,
                          vorticity=0.014,
                          rank=0.8),
        _make_shear_group(radar_name="radar_3",
                          shear_group_id="sg_4",
                          x=13.0,
                          y=23.0,
                          area=3.0,
                          rotation_diameter=1_000.0,
                          z=7300.0,
                          range_=59_000.0,
                          rotational_velocity=20.0,
                          vorticity=0.014,
                          rank=0.6),
    ]
    pool = ShearGroupPool.from_shear_groups(shear_groups)
    detection_settings = _make_detection_settings()
    object_settings = _make_object_settings(shear_group_percentiles=[50, 100])

    meso_objects = extract_meso_objects(pool, detection_settings, object_settings)

    # Coordinates are area-weighted averages
    expected_x = (10.0 * 11.0 + 12.0 * 3.0 + 12.0 * 7.0 + 13.0 * 3.0) / 24
    expected_y = (20.0 * 11.0 + 22.0 * 3.0 + 22.0 * 7.0 + 23.0 * 3.0) / 24

    assert len(meso_objects) == 1
    _assert_meso_object(meso_objects[0],
                        cell_id="cell_1",
                        rotation_type=RotationType.CYCLONIC,
                        n_radars=3,
                        radars={"radar_1", "radar_2", "radar_3"},
                        n_groups=4,
                        zmin=1000.0,
                        zmax=8000.0,
                        vertical_depth=7000.0,
                        range_min=30_000.0,
                        range_max=60_000.0,
                        rotational_velocity_mean=17.0,
                        rotational_velocity_perc={
                            50: 18.0,
                            100: 20.0
                        },
                        vorticity_mean=0.014,
                        vorticity_perc={
                            50: 0.014,
                            100: 0.016
                        },
                        rank_mean=0.6,
                        rank_perc={
                            50: 0.55,
                            100: 0.8
                        },
                        area_mean=6.0,
                        rotation_diameter_mean=2_500.0,
                        x=expected_x,
                        y=expected_y,
                        representative_percentiles={50, 100},
                        representative_shear_group_ids={"sg_1", "sg_2", "sg_3", "sg_4"})


# TODO: Decide whether to keep this feature
@pytest.mark.parametrize(
    "sg2_rotational_velocity, sg2_vorticity, sg2_area, sg3_rotational_velocity, sg3_vorticity, sg3_area, "
    "expected_50, expected_100",
    [
        pytest.param(
            13.0, 0.012, 5.0, 14.0, 0.012, 5.0, "sg_2", "sg_3", id="sg_2_and_sg_3_higher_on_rotational_vorticity"),
        pytest.param(12.0, 0.013, 5.0, 12.0, 0.014, 5.0, "sg_2", "sg_3", id="sg_2_and_sg_3_higher_on_vorticity_median"),
        pytest.param(12.0, 0.012, 4.0, 12.0, 0.012, 3.0, "sg_2", "sg_1", id="sg2_and_sg1_higher_on_area"),
    ],
)
def test_extract_meso_objects_builds_representatives(sg2_rotational_velocity: float, sg2_vorticity: float,
                                                     sg2_area: float, sg3_rotational_velocity: float,
                                                     sg3_vorticity: float, sg3_area: float, expected_50: str,
                                                     expected_100: str):
    """Representatives are correctly calculated"""

    shear_groups = [
        _make_shear_group(radar_name="radar_1",
                          shear_group_id="sg_1",
                          x=10.0,
                          y=20.0,
                          area=5.0,
                          rotation_diameter=1_000.0,
                          z=1000.0,
                          range_=30_000.0,
                          rotational_velocity=12.0,
                          vorticity=0.012,
                          rank=0.5),
        _make_shear_group(radar_name="radar_1",
                          shear_group_id="sg_2",
                          x=10.0,
                          y=20.0,
                          area=sg2_area,
                          rotation_diameter=1_000.0,
                          z=1000.0,
                          range_=30_000.0,
                          rotational_velocity=sg2_rotational_velocity,
                          vorticity=sg2_vorticity,
                          rank=0.5),
        _make_shear_group(radar_name="radar_2",
                          shear_group_id="sg_3",
                          x=10.0,
                          y=20.0,
                          area=sg3_area,
                          rotation_diameter=1_000.0,
                          z=7000.0,
                          range_=30_000.0,
                          rotational_velocity=sg3_rotational_velocity,
                          vorticity=sg3_vorticity,
                          rank=0.5),
    ]
    shear_groups_by_id = {sg.metadata.shear_group_id: sg for sg in shear_groups}
    pool = ShearGroupPool.from_shear_groups(shear_groups)
    detection_settings = _make_detection_settings()
    object_settings = _make_object_settings(shear_group_percentiles=[50, 100])

    meso_objects = extract_meso_objects(pool, detection_settings, object_settings)

    _assert_representative_matches_shear_group(meso_objects[0].representatives[50], shear_groups_by_id[expected_50])
    _assert_representative_matches_shear_group(meso_objects[0].representatives[100], shear_groups_by_id[expected_100])


def test_extract_meso_objects_rejects_single_radar_within_near_range():
    """A candidate detected by a single radar within near range is rejected within near range."""

    shear_groups = [
        _make_shear_group(shear_group_id="sg_1", range_=20_000.0),
        _make_shear_group(elevation_id=2, shear_group_id="sg_2", z=5000.0, range_=20_000.0),
    ]
    pool = ShearGroupPool.from_shear_groups(shear_groups)
    detection_settings = _make_detection_settings()
    object_settings = _make_object_settings()

    meso_objects = extract_meso_objects(pool, detection_settings, object_settings)

    assert meso_objects == []


def test_extract_meso_objects_accepts_single_radar_outside_of_near_range():
    """A candidate detected by a single radar within near range is accepted outside of near range."""

    shear_groups = [
        _make_shear_group(shear_group_id="sg_1", range_=20_500.0),
        _make_shear_group(elevation_id=2, shear_group_id="sg_2", z=5000.0, range_=20_500.0),
    ]
    pool = ShearGroupPool.from_shear_groups(shear_groups)
    detection_settings = _make_detection_settings()
    object_settings = _make_object_settings()

    meso_objects = extract_meso_objects(pool, detection_settings, object_settings)

    assert len(meso_objects) == 1
    _assert_meso_object(meso_objects[0],
                        cell_id="cell_1",
                        rotation_type=RotationType.CYCLONIC,
                        n_radars=1,
                        radars={"radar_1"},
                        n_groups=2,
                        zmin=1000.0,
                        zmax=5000.0,
                        vertical_depth=4000.0,
                        range_min=20_500.0,
                        range_max=20_500.0,
                        rotational_velocity_mean=12.0,
                        vorticity_mean=0.012,
                        rank_mean=0.8,
                        area_mean=8.0,
                        rotation_diameter_mean=2_000.0,
                        x=10.0,
                        y=20.0,
                        representative_percentiles={50},
                        representative_shear_group_ids={"sg_1", "sg_2"})


@pytest.mark.parametrize(
    "range_, z1, z2, confirmed",
    [
        pytest.param(10_000.0, 1000.0, 2499.0, False, id="inner_range_depth_insufficient"),
        pytest.param(10_000.0, 1000.0, 2500.0, True, id="inner_range_depth_sufficient"),
        pytest.param(20_000.0, 1000.0, 3999.0, False, id="near_range_depth_insufficient"),
        pytest.param(20_000.0, 1000.0, 4000.0, True, id="near_range_depth_sufficient"),
        pytest.param(60_000.0, 1000.0, 2999.0, False, id="mid_range_insufficient"),
        pytest.param(60_000.0, 1000.0, 3000.0, True, id="mid_range_sufficient"),
        pytest.param(100_000.0, 1000.0, 1999.0, False, id="far_range_insufficient"),
        pytest.param(100_000.0, 1000.0, 2000.0, True, id="far_range_sufficient"),
    ],
)
def test_extract_meso_objects_vertical_depth_criterion(range_: float, z1: float, z2: float, confirmed: bool):
    """A candidate with two radars is confirmed or rejected based on the range-dependent vertical depth threshold."""

    shear_groups = [
        _make_shear_group(shear_group_id="sg_1", z=z1, range_=range_),
        _make_shear_group(radar_name="radar_2", shear_group_id="sg_2", z=z2, range_=range_),
    ]
    pool = ShearGroupPool.from_shear_groups(shear_groups)
    detection_settings = _make_detection_settings()
    object_settings = _make_object_settings()

    meso_objects = extract_meso_objects(pool, detection_settings, object_settings)

    if confirmed:
        assert len(meso_objects) == 1
        assert meso_objects[0].cell_id == "cell_1"
    else:
        assert meso_objects == []


def test_extract_meso_objects_groups_candidates_independently_for_different_cells():
    """Candidates differing by cell_id are grouped and built into separate MesoObject instances."""

    shear_groups = [
        _make_shear_group(shear_group_id="sg_1", z=1000.0, range_=30_000.0),
        _make_shear_group(radar_name="radar_2", shear_group_id="sg_2", z=5000.0, range_=35_000.0),
        _make_shear_group(cell_id="cell_2",
                          shear_group_id="sg_3",
                          rotation_type=RotationType.ANTICYCLONIC,
                          z=2000.0,
                          range_=40_000.0),
        _make_shear_group(radar_name="radar_2",
                          cell_id="cell_2",
                          shear_group_id="sg_4",
                          rotation_type=RotationType.ANTICYCLONIC,
                          z=7000.0,
                          range_=42_000.0),
    ]
    pool = ShearGroupPool.from_shear_groups(shear_groups)
    detection_settings = _make_detection_settings()
    object_settings = _make_object_settings()

    meso_objects = extract_meso_objects(pool, detection_settings, object_settings)

    assert len(meso_objects) == 2
    cell_ids = {meso_object.cell_id for meso_object in meso_objects}
    assert cell_ids == {"cell_1", "cell_2"}
