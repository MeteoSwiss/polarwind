"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import numpy
from typing import cast
import xarray

from scipy import ndimage

from polarwind.config.meso import PatternVectorSettings, ShearGroupSettings
from polarwind.data.sweep import SweepSector
from polarwind.data.shear_group import ShearGroup, ShearGroupGeometry, ShearGroupMetadata, ShearGroupThreshold
from polarwind.data.rotation import RotationType
from polarwind.transforms import sweep_to_cartesian, distance_on_sweep
from polarwind.meso.utils import threshold_for_ranges

import logging

logger = logging.getLogger(__name__)


def calculate_pattern_vector_mask(
    azimuthal_shear: SweepSector,
    rotation_type: RotationType,
    settings: PatternVectorSettings,
) -> xarray.DataArray:
    """Build a mask selecting regions of high azimuthal shear consistent with the given rotation type.

    :param azimuthal_shear: Sweep sector containing the azimuthal shear field.
    :param rotation_type: Rotation type to select for (cyclonic or anticyclonic).
    :param settings: Settings controlling the shear threshold and minimum region size.
    :return: Boolean mask with the same shape as `azimuthal_shear`, true where a valid pattern vector region is found.
    """

    shear = azimuthal_shear.array

    if shear.dims[0] != shear.azimuth.name:
        raise ValueError("Azimuth dimension must be the first dimension")

    # Set range-dependent threshold for azimuthal shear
    ranges = shear.range.to_numpy()
    range_threshold = threshold_for_ranges(ranges, settings.min_shear)

    # Cyclonic rotation corresponds to positive shear, anticyclonic to negative shear
    sign = 1 if rotation_type is RotationType.CYCLONIC else -1

    # Select regions of high azimuthal shear based on the range-dependent threshold
    threshold_mask: numpy.ndarray = (sign * shear.to_numpy() >= range_threshold)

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
    valid_labels = ((sizes_px >= settings.min_length_px) & (sizes_physical >= settings.min_length))
    valid_labels[0] = False

    mask = xarray.zeros_like(shear)
    mask.data = valid_labels[labels]

    return mask


def calculate_shear_groups(dealiased_velocity: SweepSector, pattern_vector_mask: xarray.DataArray,
                           shear_group_settings: ShearGroupSettings, rotation_type: RotationType) -> list[ShearGroup]:
    """Build the list of shear groups found within a pattern vector mask.

    :param dealiased_velocity: Sweep sector containing the dealiased velocity field.
    :param pattern_vector_mask: Boolean mask selecting candidate pattern vector regions.
    :param shear_group_settings: Settings used to compute and filter shear groups.
    :param rotation_type: Rotation type associated with the mask (cyclonic or anticyclonic).
    :return: The list of shear groups that pass the configured thresholds.
    """

    labels, nlabels = cast(tuple[numpy.ndarray, int], ndimage.label(pattern_vector_mask))

    range_grid, azimuth_grid = numpy.meshgrid(dealiased_velocity.array.range, dealiased_velocity.array.azimuth)
    x_grid, y_grid, z_grid = sweep_to_cartesian(range_grid, azimuth_grid, dealiased_velocity.elevation.elevation_deg,
                                                dealiased_velocity.radar.x, dealiased_velocity.radar.y,
                                                dealiased_velocity.radar.height)

    shear_group_list = []
    azimuthal_pixel_size = dealiased_velocity.azimuthal_pixel_size().broadcast_like(dealiased_velocity.array).to_numpy()

    for label_id in range(1, nlabels + 1):
        region_indices = (labels == label_id)

        shear_group_id = f"{dealiased_velocity.radar.name}_{dealiased_velocity.elevation.id}_{label_id}"

        shear_group_metadata = ShearGroupMetadata(radar_name=dealiased_velocity.radar.name,
                                                  elevation_id=dealiased_velocity.elevation.id,
                                                  cell_id=dealiased_velocity.cell_id,
                                                  timestamp=dealiased_velocity.timestamp,
                                                  shear_group_id=shear_group_id,
                                                  rotation_type=rotation_type)

        shear_group = _shear_group(dealiased_velocity, region_indices, range_grid, azimuth_grid, x_grid, y_grid, z_grid,
                                   azimuthal_pixel_size, shear_group_metadata, shear_group_settings)

        if not _shear_group_passes_thresholds(shear_group, shear_group_settings):
            continue

        shear_group_list.append(shear_group)

    return shear_group_list


def _get_principal_axes_length(x_group: numpy.ndarray, y_group: numpy.ndarray) -> tuple[float, float]:
    """Return the minor and major axis lengths of the PCA ellipse fitted to the given points."""

    x_group_centered = x_group - x_group.mean()
    y_group_centered = y_group - y_group.mean()

    cov = numpy.cov(x_group_centered, y_group_centered)

    eigenvalues, _ = numpy.linalg.eigh(cov)

    minor_axis = numpy.sqrt(eigenvalues[0])
    major_axis = numpy.sqrt(eigenvalues[-1])

    return minor_axis, major_axis


def _shear_group(dealiased_velocity: SweepSector, region_indices: numpy.ndarray, range_grid: numpy.ndarray,
                 azimuth_grid: numpy.ndarray, x_grid: numpy.ndarray, y_grid: numpy.ndarray, z_grid: numpy.ndarray,
                 azimuthal_pixel_size: numpy.ndarray, shear_group_metadata: ShearGroupMetadata,
                 shear_group_settings: ShearGroupSettings) -> ShearGroup:
    """Build a single `ShearGroup` from the pixels of one labeled pattern vector region."""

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

    rotation_diameter = distance_on_sweep(range_a=range_group[velocity_min_index],
                                          azimuth_a=azimuth_group[velocity_min_index],
                                          range_b=range_group[velocity_max_index],
                                          azimuth_b=azimuth_group[velocity_max_index],
                                          elevation_deg=dealiased_velocity.elevation.elevation_deg)

    area = float(azimuthal_pixel_size_group.sum() * dealiased_velocity.elevation.resolution.range)

    # Length ratio calculation using range / azimuth coordinate span
    span_range = range_group.max() - range_group.min()
    max_azimuth_index = numpy.argmax(azimuth_group)
    min_azimuth_index = numpy.argmin(azimuth_group)
    span_azimuth = float((azimuth_group[max_azimuth_index] - azimuth_group[min_azimuth_index]) *
                         azimuthal_pixel_size_group[[max_azimuth_index, min_azimuth_index]].mean())
    range_azimuth_span_ratio = span_range / span_azimuth if span_azimuth > 0 else float("inf")

    # Length ratio calculation in Cartesian coordinates using PCA
    min_axis, max_axis = _get_principal_axes_length(x_group, y_group)
    pca_axis_ratio = max_axis / min_axis

    range_mean = range_group.mean()
    rotational_velocity_threshold = float(
        threshold_for_ranges(numpy.asarray(range_mean), shear_group_settings.rotational_velocity))

    vorticity_threshold = float(threshold_for_ranges(numpy.asarray(range_mean), shear_group_settings.vorticity))

    geometry = ShearGroupGeometry(
        x=x_group.mean(),
        y=y_group.mean(),
        z=z_group.mean(),
        range=range_mean,
        azimuth=azimuth_group.mean(),
        area=area,
        pca_axis_ratio=pca_axis_ratio,
        range_azimuth_span_ratio=range_azimuth_span_ratio,
        rotation_diameter=rotation_diameter,
    )

    threshold = ShearGroupThreshold(rotational_velocity=rotational_velocity_threshold, vorticity=vorticity_threshold)

    rotational_velocity = (max_velocity - min_velocity) / 2
    vorticity = 4 * rotational_velocity / rotation_diameter
    rank = numpy.average([rotational_velocity / rotational_velocity_threshold - 1, vorticity / vorticity_threshold - 1],
                         weights=[1, 0.25]) * 5

    return ShearGroup(geometry=geometry,
                      rotational_velocity=rotational_velocity,
                      vorticity=vorticity,
                      rank=rank,
                      threshold=threshold,
                      metadata=shear_group_metadata)


def _shear_group_passes_thresholds(shear_group: ShearGroup, shear_group_settings: ShearGroupSettings) -> bool:
    """Return whether a shear group meets the configured rotation and size thresholds."""

    if shear_group.rotational_velocity < shear_group.threshold.rotational_velocity:
        return False

    if shear_group.vorticity < shear_group.threshold.vorticity:
        return False

    size_settings = shear_group_settings.size
    if not (size_settings.length_ratio_min <= shear_group.geometry.range_azimuth_span_ratio <=
            size_settings.length_ratio_max):
        return False
    if not (shear_group.geometry.pca_axis_ratio <= size_settings.length_ratio_max):
        return False
    if not (size_settings.rotation_diameter_min <= shear_group.geometry.rotation_diameter <=
            size_settings.rotation_diameter_max):
        return False
    return True
