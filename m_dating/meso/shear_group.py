from datetime import datetime
import numpy
import pandas
from dataclasses import dataclass
from typing import cast
import xarray

from scipy import ndimage
from skimage.measure import regionprops

from m_dating.config.radar import Elevation
from m_dating.config.meso import PatternVectorSettings, ShearGroupSettings
from m_dating.data.sweep import SweepSector

from m_dating.transforms import sweep_to_cartesian, distance_on_sweep

from m_dating.data.shear_group import ShearGroup, ShearGroupGeometry, ShearGroupMetadata
from m_dating.data.rotation import RotationType

from m_dating.meso.utils import threshold_for_ranges

import logging
logger = logging.getLogger(__name__)


def calculate_pattern_vector_mask(
    azimuthal_shear: SweepSector,
    rotation_type: RotationType,
    elevation: Elevation,
    settings: PatternVectorSettings,
) -> xarray.DataArray:

    shear = azimuthal_shear.array

    if shear.dims[0] != shear.azimuth.name:
        raise ValueError("Azimuth dimension must be the first dimension")


    # Set range-dependent threshold for azimuthal shear
    ranges = shear.range.to_numpy()
    range_threshold = threshold_for_ranges(ranges, elevation, settings.min_shear)


    # Cyclonic rotation corresponds to positive shear, anticyclonic to negative shear
    sign = 1 if rotation_type is RotationType.CYCLONIC else -1

    # Select regions of high azimuthal shear based on the range-dependent threshold
    threshold_mask: numpy.ndarray = (
        sign * shear.to_numpy() >= range_threshold
    )

    # Select connected components in the azimuthal direction (1D connectivity)
    labels, _ = cast(
        tuple[numpy.ndarray, int],
        ndimage.label(
            threshold_mask,
            structure=[[0, 1, 0]] * settings.min_length_px,
        ),
    )

    # Calculate the size of each labeled region in pixels and in physical units
    sizes_px = numpy.bincount(labels.ravel())
    sizes_physical = numpy.bincount(
        labels.ravel(),
        weights=azimuthal_shear.azimuthal_pixel_size().broadcast_like(azimuthal_shear.array).to_numpy().ravel(),
    )

    # Select only the labels that meet the minimum size requirements in both pixels and physical units
    valid_labels = (
        (sizes_px >= settings.min_length_px)
        & (sizes_physical >= settings.min_length)
    )
    valid_labels[0] = False

    mask = xarray.zeros_like(shear)
    mask.data = valid_labels[labels]

    return mask


def _shear_group(dealiased_velocity: SweepSector, region_indices: numpy.ndarray,
                           range_grid: numpy.ndarray, azimuth_grid: numpy.ndarray,
                           x_grid: numpy.ndarray, y_grid: numpy.ndarray, z_grid: numpy.ndarray,
                           azimuthal_pixel_size: numpy.ndarray,
                           shear_group_metadata: ShearGroupMetadata) -> ShearGroup:

    dealiased_velocity_group = dealiased_velocity.array.data[region_indices]
    range_group = range_grid[region_indices]
    azimuth_group = azimuth_grid[region_indices]
    azimuthal_pixel_size_group = azimuthal_pixel_size[region_indices]
    x_group = x_grid[region_indices]
    y_group = y_grid[region_indices]
    z_group = z_grid[region_indices]

    velocity_min_index = numpy.argmin(dealiased_velocity_group)
    velocity_max_index = numpy.argmax(dealiased_velocity_group)

    min_velocity = dealiased_velocity_group[velocity_min_index]
    max_velocity = dealiased_velocity_group[velocity_max_index]

    rotation_patch_diameter = float(distance_on_sweep(
        range_a=range_group[velocity_min_index],
        azimuth_a=azimuth_group[velocity_min_index],
        range_b=range_group[velocity_max_index],
        azimuth_b=azimuth_group[velocity_max_index],
        elevation_deg=dealiased_velocity.elevation.elevation_deg
    ))

    area = float(azimuthal_pixel_size_group.sum() * dealiased_velocity.elevation.resolution.range)
    length_range = range_group.max() - range_group.min()
    length_azimuth = float((azimuth_group.max() - azimuth_group.min()) * azimuthal_pixel_size_group.mean())
    length_ratio = length_range / length_azimuth if length_azimuth > 0 else float("inf")

    geometry = ShearGroupGeometry(
        x=x_group.mean(),
        y=y_group.mean(),
        z=z_group.mean(),
        distance=range_group.mean(),
        area=area,
        length_ratio=length_ratio,
        rotation_patch_diameter=rotation_patch_diameter,
    )

    rotational_velocity = (max_velocity - min_velocity) / 2
    vorticity = 4 * rotational_velocity / rotation_patch_diameter

    return ShearGroup(geometry=geometry, rotational_velocity=rotational_velocity, vorticity=vorticity,
                      metadata=shear_group_metadata)


def _shear_group_passes_thresholds(shear_group: ShearGroup, elevation: Elevation, shear_group_settings: ShearGroupSettings) -> bool:
    geometry = shear_group.geometry

    rotational_velocity_threshold = float(threshold_for_ranges(numpy.asarray(geometry.distance), elevation, shear_group_settings.rotational_velocity))
    if shear_group.rotational_velocity < rotational_velocity_threshold:
        return False

    vorticity_threshold = float(threshold_for_ranges(numpy.asarray(geometry.distance), elevation, shear_group_settings.vorticity))
    if shear_group.vorticity < vorticity_threshold:
        return False

    size_settings = shear_group_settings.size
    if not (size_settings.length_ratio_min <= geometry.length_ratio <= size_settings.length_ratio_max):
        return False
    if not (size_settings.rotation_diameter_min <= geometry.rotation_patch_diameter <= size_settings.rotation_diameter_max):
        return False

    return True


def calculate_shear_groups(dealiased_velocity: SweepSector, pattern_vector_mask: xarray.DataArray,
                            shear_group_settings: ShearGroupSettings) -> list[ShearGroup]:

    shear_group_metadata = ShearGroupMetadata(
        radar_name=dealiased_velocity.radar.name,
        elevation_id=dealiased_velocity.elevation.id,
        cell_id=dealiased_velocity.cell_id,
        timestamp=dealiased_velocity.timestamp,
    )

    labels, nlabels = cast(tuple[numpy.ndarray, int], ndimage.label(pattern_vector_mask))

    range_grid, azimuth_grid = numpy.meshgrid(dealiased_velocity.array.range, dealiased_velocity.array.azimuth)
    x_grid, y_grid, z_grid = sweep_to_cartesian(range_grid, azimuth_grid, dealiased_velocity.elevation.elevation_deg,
                                        dealiased_velocity.radar.x, dealiased_velocity.radar.y, dealiased_velocity.radar.height)

    shear_group_list = []
    azimuthal_pixel_size = dealiased_velocity.azimuthal_pixel_size().broadcast_like(dealiased_velocity.array).to_numpy()


    for label_id in range(1, nlabels + 1):
        region_indices = (labels == label_id)

        shear_group_metadata.shear_group_id = label_id
        shear_group = _shear_group(dealiased_velocity, region_indices, range_grid, azimuth_grid,
                                   x_grid, y_grid, z_grid, azimuthal_pixel_size,
                                   shear_group_metadata)

        if not _shear_group_passes_thresholds(shear_group, dealiased_velocity.elevation, shear_group_settings):
            continue

        #logger.debug(f"Radar {dealiased_velocity.radar.name}, elevation {dealiased_velocity.elevation.id}, shear group {label_id}: {shear_group} passes thresholds")
        shear_group_list.append(shear_group)

    return shear_group_list
