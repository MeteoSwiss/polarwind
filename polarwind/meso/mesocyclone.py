"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import logging
from collections.abc import Iterable
from time import perf_counter

import numpy
import pandas

from polarwind.config.cell import CellPolygon
from polarwind.config.meso import MesoConfig, MesoObjectSettings, MesoDetectionSettings
from polarwind.data.cell import CellMask
from polarwind.data.rotation import RotationType
from polarwind.data.shear_group import ShearGroup, ShearGroupPool
from polarwind.data.mesocyclone import MesoObject, MesoGeometry, ShearGroupRepresentative
from polarwind.data.sweep import SweepData, SweepDataInput, SweepSector
from polarwind.meso.azimuthal_shear import calculate_azimuthal_shear, preprocess_dealiased_velocity
from polarwind.meso.shear_group import calculate_pattern_vector_mask, calculate_shear_groups
from polarwind.meso.utils import threshold_for_ranges
from polarwind.transforms import apply_sweep_mask, cell_mask_to_sweep, make_cell_mask

logger = logging.getLogger(__name__)


def detect_mesocyclones(dealiased_velocity_sweeps: Iterable[SweepDataInput], cells: Iterable[CellPolygon],
                        meso_config: MesoConfig) -> list[MesoObject]:
    """Run the mesocyclone detection algorithm for a single timestamp.

    :param dealiased_velocity_sweeps: Dealiased radial velocity sweeps for the timestamp, one per radar and elevation.
        Loading the underlying arrays (e.g. from the filesystem) is left to the caller.
    :param cells: Thunderstorm cells to search for rotation within, at the same timestamp.
    :param meso_config: Settings controlling every stage of the detection algorithm.
    :return: The list of mesocyclone objects detected at the timestamp.
    """

    cell_masks = {
        cell.id: make_cell_mask(cell, meso_config.cell_mask_settings.cartesian_resolution,
                                meso_config.cell_mask_settings.cartesian_mask_dilation_px)
        for cell in cells
    }

    shear_groups: list[ShearGroup] = []
    radar_elapsed_s: dict[str, float] = {}
    radar_n_shear_groups: dict[str, int] = {}
    for dealiased_velocity_sweep in dealiased_velocity_sweeps:
        start = perf_counter()
        sweep_shear_groups = _detect_shear_groups(dealiased_velocity_sweep, cell_masks, meso_config)

        radar_name = dealiased_velocity_sweep.radar.name
        radar_elapsed_s[radar_name] = radar_elapsed_s.get(radar_name, 0.0) + perf_counter() - start
        radar_n_shear_groups[radar_name] = radar_n_shear_groups.get(radar_name, 0) + len(sweep_shear_groups)

        shear_groups += sweep_shear_groups

    total_elapsed_s = _log_radar_processing(radar_elapsed_s, radar_n_shear_groups)

    shear_group_pool = ShearGroupPool.from_shear_groups(shear_groups)
    meso_objects = extract_meso_objects(shear_group_pool, meso_config.meso_detection_settings,
                                       meso_config.meso_extraction_settings)
    logger.debug("n_meso_objects=%d, processed in %0.3fs", len(meso_objects), total_elapsed_s)

    return meso_objects


def _log_radar_processing(radar_elapsed_s: dict[str, float], radar_n_shear_groups: dict[str, int]) -> float:
    """Log the processing time and shear-group count of each radar, and return the total processing time."""

    for radar_name, elapsed_s in radar_elapsed_s.items():
        logger.debug("Radar=%s: processed in %0.3fs, n_shear_groups=%d", radar_name, elapsed_s,
                     radar_n_shear_groups[radar_name])
    return sum(radar_elapsed_s.values())


def _detect_shear_groups(dealiased_velocity_sweep: SweepDataInput, cell_masks: dict[str, CellMask],
                         meso_config: MesoConfig) -> list[ShearGroup]:
    """Detect cyclonic and anticyclonic shear groups for every cell within a single sweep."""

    dv_data = SweepData.from_input(dealiased_velocity_sweep)

    shear_groups: list[ShearGroup] = []
    for cell_mask in cell_masks.values():
        dv_sector = _mask_sweep_for_cell(dv_data, cell_mask, meso_config)
        if dv_sector is None:
            continue
        shear_groups += _detect_shear_groups_in_sector(dv_sector, meso_config)

    return shear_groups


def _mask_sweep_for_cell(dv_data: SweepData, cell_mask: CellMask, meso_config: MesoConfig) -> SweepSector | None:
    """Mask a sweep to a cell's extent, or return None if the resulting sector is empty."""

    sweep_mask = cell_mask_to_sweep(cell_mask, dv_data.radar, dv_data.elevation,
                                    meso_config.cell_mask_settings.max_range)
    dv_sector = apply_sweep_mask(dv_data, sweep_mask)
    if dv_sector.array.size == 0 or not dv_sector.array.any():
        return None
    return dv_sector


def _detect_shear_groups_in_sector(dv_sector: SweepSector, meso_config: MesoConfig) -> list[ShearGroup]:
    """Run azimuthal shear and pattern-vector detection, returning shear groups of both rotation types."""

    preprocessed_dv = preprocess_dealiased_velocity(dv_sector, meso_config.preproc_settings)
    azimuthal_shear = calculate_azimuthal_shear(preprocessed_dv, meso_config.azimuthal_shear_settings)

    shear_groups: list[ShearGroup] = []
    for rotation_type in RotationType:
        pattern_vector_mask = calculate_pattern_vector_mask(azimuthal_shear, rotation_type,
                                                            meso_config.pattern_vector_settings)
        shear_groups += calculate_shear_groups(preprocessed_dv, pattern_vector_mask, meso_config.shear_group_settings,
                                              rotation_type)

    return shear_groups


def extract_meso_objects(shear_group_pool: ShearGroupPool, detection_settings: MesoDetectionSettings,
                         meso_object_settings: MesoObjectSettings) -> list[MesoObject]:
    """Group shear groups by timestamp, cell and rotation type, confirm each candidate
    rotation against the detection settings, and build the resulting `MesoObject` list.

    :param shear_group_pool: Pool of shear groups to extract meso objects from.
    :param detection_settings: Settings used to confirm rotation candidates.
    :param meso_object_settings: Settings used to build each meso object.
    :return: The list of extracted meso objects.
    """

    _pool_df = shear_group_pool.df
    if _pool_df.empty:
        return []

    meso_object_list = []
    for _, meso_candidate_df in _pool_df.groupby(["timestamp", "cell_id", "rotation_type"]):

        if not _rotation_is_confirmed(meso_candidate_df, detection_settings):
            continue

        meso_object_shear_group_pool = ShearGroupPool(meso_candidate_df)
        meso_object_list.append(_build_meso_object(meso_object_shear_group_pool, meso_object_settings))

    return meso_object_list


def _rotation_is_confirmed(meso_candidate_df: pandas.DataFrame, detection_settings: MesoDetectionSettings) -> bool:
    """Check a rotation candidate against the second radar and vertical depth criteria."""

    # Second radar criterion
    if (detection_settings.second_radar_criterion.near
            and (meso_candidate_df.range.median() <= detection_settings.second_radar_criterion.range_near)
            and len(meso_candidate_df.radar_name.unique()) == 1):
        return False

    # Vertical depth criterion
    vertical_depth = meso_candidate_df.z.max() - meso_candidate_df.z.min()
    if not vertical_depth >= threshold_for_ranges(meso_candidate_df.range.min(),
                                                  detection_settings.vertical_size_threshold):
        return False

    return True


def _percentile_and_mean(series: pandas.Series, percentiles: list[float]) -> tuple[dict[float, float], float]:
    """Compute the percentile mapping and mean of a shear-group pool column."""
    return dict(zip(percentiles, numpy.percentile(series, percentiles))), series.mean()


def _build_meso_object(meso_object_shear_group_pool: ShearGroupPool,
                       meso_object_settings: MesoObjectSettings) -> MesoObject:
    """Aggregate a pool of shear groups belonging to the same meso object into a `MesoObject`."""

    _df = meso_object_shear_group_pool.df

    assert _df["timestamp"].nunique() == 1, "Multiple timestamps in meso object"
    assert _df["cell_id"].nunique() == 1, "Multiple cell IDs in meso object "
    assert _df["rotation_type"].nunique() == 1, "Multiple rotation types in meso object"

    percentiles = meso_object_settings.shear_group_percentiles
    rotational_velocity_percentile, rotational_velocity_mean = _percentile_and_mean(_df.rotational_velocity,
                                                                                   percentiles)
    vorticity_percentile, vorticity_mean = _percentile_and_mean(_df.vorticity, percentiles)
    rank_percentile, rank_mean = _percentile_and_mean(_df['rank'], percentiles)

    radars = list(_df.radar_name.unique())
    meso_object_shear_groups = meso_object_shear_group_pool.to_shear_group_essentials()

    return MesoObject(timestamp=_df.timestamp.iloc[0],
                      cell_id=_df.cell_id.iloc[0],
                      rotation_type=_df.rotation_type.iloc[0],
                      rotational_velocity_percentile=rotational_velocity_percentile,
                      rotational_velocity_mean=rotational_velocity_mean,
                      vorticity_percentile=vorticity_percentile,
                      vorticity_mean=vorticity_mean,
                      rank_mean=rank_mean,
                      rank_percentile=rank_percentile,
                      geometry=_build_meso_geometry(_df, percentiles),
                      representatives=_build_representatives(meso_object_shear_group_pool, percentiles),
                      radars=radars,
                      n_radars=len(radars),
                      n_groups=len(meso_object_shear_groups),
                      range_min=_df.range.min(),
                      range_max=_df.range.max(),
                      shear_groups=meso_object_shear_groups)


def _build_meso_geometry(shear_group_df: pandas.DataFrame, percentiles: list[float]) -> MesoGeometry:
    """Aggregate the geometry of the shear groups belonging to the same meso object."""

    area_percentile, area_mean = _percentile_and_mean(shear_group_df.area, percentiles)
    rotation_diameter_percentile, rotation_diameter_mean = _percentile_and_mean(shear_group_df.rotation_diameter,
                                                                                percentiles)
    zmin = shear_group_df.z.min()
    zmax = shear_group_df.z.max()

    return MesoGeometry(x=numpy.average(shear_group_df.x, weights=shear_group_df.area),
                        y=numpy.average(shear_group_df.y, weights=shear_group_df.area),
                        zmin=zmin,
                        zmax=zmax,
                        vertical_depth=zmax - zmin,
                        area_mean=area_mean,
                        area_percentile=area_percentile,
                        rotation_diameter_mean=rotation_diameter_mean,
                        rotation_diameter_percentile=rotation_diameter_percentile)


def _build_representatives(meso_object_shear_group_pool: ShearGroupPool,
                           percentiles: list[float]) -> dict[int, ShearGroupRepresentative]:
    """Select, for each percentile, the shear group that best represents the meso object."""

    representatives = {}
    for percentile in percentiles:
        repr_row = _select_representative_at_percentile(meso_object_shear_group_pool, percentile)
        representatives[int(percentile)] = ShearGroupRepresentative(shear_group_id=repr_row.shear_group_id,
                                                                    rotational_velocity=repr_row.rotational_velocity,
                                                                    vorticity=repr_row.vorticity,
                                                                    area=repr_row.area,
                                                                    rank=repr_row['rank'])
    return representatives


def _select_representative_at_percentile(meso_object_shear_group_pool: ShearGroupPool,
                                         percentile: float) -> pandas.Series:
    """Select a representative using a multi-dimensional distance function with equal weights, and
     minimizing the distance from the corresponding percentiles.
    """

    _df = meso_object_shear_group_pool.df.copy(deep=True)

    _df.reset_index(drop=True, inplace=True)

    # Normalize data
    rotv = _normalize(numpy.asarray(_df.rotational_velocity))
    vort = _normalize(numpy.asarray(_df.vorticity))
    area = _normalize(numpy.asarray(_df.area))

    # rows: shear_group members, columns: parameters
    z = numpy.array([rotv, vort, area]).transpose()

    percentile_mediod = numpy.percentile(z, percentile, axis=0)
    z_shifted = z - percentile_mediod

    # Give equal wieght to all parameters
    distances = numpy.diag(z_shifted @ z_shifted.transpose())

    return _df.iloc[numpy.argmin(distances)]


def _normalize(x: numpy.ndarray) -> numpy.ndarray:
    """Return `x` standardized to zero mean and unit standard deviation."""
    norm = numpy.std(x) if numpy.std(x) > 0 else 1
    return (x - numpy.mean(x)) / norm
