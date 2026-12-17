"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from datetime import datetime

import numpy

from polarwind.config.cell import CellPolygon
from polarwind.config.meso import (CellMaskSettings, MesoConfig, MesoDetectionSettings, MesoObjectSettings,
                                   PatternVectorSettings, PatternVectorShearThreshold, SecondRadarCriterion,
                                   ShearGroupRotationalVelocityThreshold, ShearGroupSettings, ShearGroupSizeSettings,
                                   ShearGroupVorticityThreshold, VerticalDepthThreshold)
from polarwind.config.radar import Elevation, PolarResolution, Radar
from polarwind.data.sweep import SweepDataInput
from polarwind.meso.mesocyclone import detect_mesocyclones

TIMESTAMP = datetime(2026, 1, 1, 12, 0, 0)

# Rotation pattern placed at azimuth bins 10/11/12 (10.5/11.5/12.5 deg) and range bins 8/9/10 (8500/9500/10500 m),
# reused from the passing-region fixture in test_shear_group.py.
_ROTATION_AZIMUTH_SLICE = slice(10, 13)
_ROTATION_RANGE_SLICE = slice(8, 11)
_ROTATION_DATA = [[-20.0, -12.0, -10.0], [0.0, 5.0, 7.0], [18.0, 12.0, 17.0]]

# Cartesian bounding box of the rotation pattern above, for the radar/elevation defined in _make_elevation below.
_CELL_X = [549.0, 3272.6, 3272.6, 549.0]
_CELL_Y = [7298.5, 7298.5, 11324.2, 11324.2]

# A second rotation pattern at azimuth bins 100/101/102, spatially disjoint from the one above.
_ROTATION_AZIMUTH_SLICE_2 = slice(100, 103)
_CELL_2_X = [7298.5, 11324.2, 11324.2, 7298.5]
_CELL_2_Y = [-3272.6, -3272.6, -549.0, -549.0]


def _make_elevation(elevation_id: int = 1, elevation_deg: float = 0.0) -> Elevation:
    return Elevation(id=elevation_id,
                     elevation_deg=elevation_deg,
                     resolution=PolarResolution(range=1000.0, azimuth=1.0),
                     nyquist=50.0,
                     range_min=0.0,
                     range_max=20_000.0,
                     azimuth_min_deg=0.0,
                     azimuth_max_deg=360.0)


def _make_rotation_sweep(radar: Radar, elevation: Elevation, two_rotations: bool = False) -> SweepDataInput:
    array = numpy.zeros((elevation.azimuth_nbins, elevation.range_nbins))
    array[_ROTATION_AZIMUTH_SLICE, _ROTATION_RANGE_SLICE] = _ROTATION_DATA
    if two_rotations:
        array[_ROTATION_AZIMUTH_SLICE_2, _ROTATION_RANGE_SLICE] = _ROTATION_DATA
    return SweepDataInput(prod_name="DV", timestamp=TIMESTAMP, radar=radar, elevation=elevation, array=array)


def _make_cell(cell_id: str = "cellA") -> CellPolygon:
    return CellPolygon(id=cell_id, timestamp=TIMESTAMP, x=_CELL_X, y=_CELL_Y)


def _make_second_cell(cell_id: str = "cellB") -> CellPolygon:
    return CellPolygon(id=cell_id, timestamp=TIMESTAMP, x=_CELL_2_X, y=_CELL_2_Y)


def _make_permissive_meso_config() -> MesoConfig:
    """Build a MesoConfig with loose thresholds, so that detection hinges on the sweep/cell wiring rather
    than on tuning specific threshold values (those are covered by dedicated unit tests elsewhere)."""

    return MesoConfig(
        cell_mask_settings=CellMaskSettings(cartesian_resolution=500.0,
                                            cartesian_mask_dilation_px=1,
                                            max_range=50_000.0),
        pattern_vector_settings=PatternVectorSettings(min_shear=PatternVectorShearThreshold(inner=1e-9,
                                                                                            near=1e-9,
                                                                                            far=1e-9),
                                                      min_length_px=3,
                                                      min_length=0.0),
        shear_group_settings=ShearGroupSettings(rotational_velocity=ShearGroupRotationalVelocityThreshold(inner=1.0,
                                                                                                          near=1.0,
                                                                                                          far=1.0),
                                                vorticity=ShearGroupVorticityThreshold(inner=1e-9, near=1e-9, far=1e-9),
                                                size=ShearGroupSizeSettings(rotation_diameter_min=0.0,
                                                                            rotation_diameter_max=1e9,
                                                                            length_ratio_min=0.0,
                                                                            length_ratio_max=1e9)),
        meso_detection_settings=MesoDetectionSettings(second_radar_criterion=SecondRadarCriterion(near=False),
                                                      vertical_size_threshold=VerticalDepthThreshold(inner=0.0,
                                                                                                     near=0.0,
                                                                                                     far=0.0)),
        meso_extraction_settings=MesoObjectSettings(shear_group_percentiles=[50]),
    )


def test_detect_mesocyclones_returns_meso_object_for_single_sweep_and_cell():
    """A single sweep overlapping a single cell produces one confirmed mesocyclone."""

    radar = Radar(name="R1", x=0.0, y=0.0, height=0.0)
    sweep = _make_rotation_sweep(radar, _make_elevation())
    cell = _make_cell()

    meso_objects = detect_mesocyclones([sweep], [cell], _make_permissive_meso_config())

    assert len(meso_objects) == 1
    assert meso_objects[0].cell_id == "cellA"
    assert meso_objects[0].n_radars == 1
    assert meso_objects[0].n_groups == 1


def test_detect_mesocyclones_accumulates_shear_groups_across_sweeps():
    """Shear groups detected in different sweeps for the same cell are merged into a single mesocyclone."""

    radar = Radar(name="R1", x=0.0, y=0.0, height=0.0)
    sweep_1 = _make_rotation_sweep(radar, _make_elevation(elevation_id=1, elevation_deg=0.0))
    sweep_2 = _make_rotation_sweep(radar, _make_elevation(elevation_id=2, elevation_deg=5.0))
    cell = _make_cell()

    meso_objects = detect_mesocyclones([sweep_1, sweep_2], [cell], _make_permissive_meso_config())

    assert len(meso_objects) == 1
    assert meso_objects[0].n_groups == 2
    assert meso_objects[0].n_radars == 1


def test_detect_mesocyclones_returns_one_meso_object_per_cell():
    """Each cell with its own rotation pattern produces its own mesocyclone."""

    radar = Radar(name="R1", x=0.0, y=0.0, height=0.0)
    sweep = _make_rotation_sweep(radar, _make_elevation(), two_rotations=True)
    cell_a = _make_cell()
    cell_b = _make_second_cell()

    meso_objects = detect_mesocyclones([sweep], [cell_a, cell_b], _make_permissive_meso_config())

    assert {meso_object.cell_id for meso_object in meso_objects} == {"cellA", "cellB"}
    assert all(meso_object.n_groups == 1 for meso_object in meso_objects)


def test_detect_mesocyclones_returns_empty_list_when_no_sweeps_given():
    """No mesocyclones are detected, rather than raising, when no sweeps are provided."""

    meso_objects = detect_mesocyclones([], [_make_cell()], _make_permissive_meso_config())

    assert not meso_objects


def test_detect_mesocyclones_returns_empty_list_when_no_cells_given():
    """No mesocyclones are detected, rather than raising, when no cells are provided."""

    radar = Radar(name="R1", x=0.0, y=0.0, height=0.0)
    sweep = _make_rotation_sweep(radar, _make_elevation())

    meso_objects = detect_mesocyclones([sweep], [], _make_permissive_meso_config())

    assert not meso_objects


def test_detect_mesocyclones_ignores_cells_with_no_overlapping_sweep_data():
    """A cell whose extent does not overlap any sweep contributes no mesocyclone."""

    radar = Radar(name="R1", x=0.0, y=0.0, height=0.0)
    sweep = _make_rotation_sweep(radar, _make_elevation())
    cell = _make_cell()
    unrelated_cell = CellPolygon(id="cellB",
                                 timestamp=TIMESTAMP,
                                 x=[40_000, 41_000, 41_000, 40_000],
                                 y=[40_000, 40_000, 41_000, 41_000])

    meso_objects = detect_mesocyclones([sweep], [cell, unrelated_cell], _make_permissive_meso_config())

    assert [meso_object.cell_id for meso_object in meso_objects] == ["cellA"]
