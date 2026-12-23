"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""
from dataclasses import dataclass
from typing import cast
import logging

import numpy
import xarray

from scipy import ndimage

from polarwind.config.meso import PatternVectorSettings, ShearGroupSettings
from polarwind.data.sweep import SweepSector
from polarwind.data.shear_group import ShearGroup, ShearGroupGeometry, ShearGroupMetadata, ShearGroupThreshold
from polarwind.data.rotation import RotationType
from polarwind.transforms import sweep_to_cartesian, distance_on_sweep
from polarwind.meso.utils import threshold_for_ranges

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
    threshold_mask: numpy.ndarray = sign * shear.to_numpy() >= range_threshold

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
    valid_labels = (sizes_px >= settings.min_length_px) & (sizes_physical >= settings.min_length)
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

    grids = _SectorGrids.from_sector(dealiased_velocity)

    shear_group_list = []
    for label_id in range(1, nlabels + 1):
        region_indices = labels == label_id

        shear_group_id = f"{dealiased_velocity.radar.name}_{dealiased_velocity.elevation.id}_{label_id}"

        shear_group_metadata = ShearGroupMetadata(radar_name=dealiased_velocity.radar.name,
                                                  elevation_id=dealiased_velocity.elevation.id,
                                                  cell_id=dealiased_velocity.cell_id,
                                                  timestamp=dealiased_velocity.timestamp,
                                                  shear_group_id=shear_group_id,
                                                  rotation_type=rotation_type)

        shear_group = _shear_group(dealiased_velocity, region_indices, grids, shear_group_metadata,
                                   shear_group_settings)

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


@dataclass(frozen=True)
class _SectorGrids:
    """Per-pixel coordinates of a sweep sector, as arrays shaped like the sector data."""

    range: numpy.ndarray
    azimuth: numpy.ndarray
    x: numpy.ndarray
    y: numpy.ndarray
    z: numpy.ndarray
    azimuthal_pixel_size: numpy.ndarray

    @classmethod
    def from_sector(cls, sector: SweepSector) -> "_SectorGrids":
        """Compute the polar and Cartesian coordinates of every pixel of a sweep sector."""
        range_grid, azimuth_grid = numpy.meshgrid(sector.array.range, sector.array.azimuth)
        x_grid, y_grid, z_grid = sweep_to_cartesian(range_grid, azimuth_grid, sector.elevation.elevation_deg,
                                                    sector.radar.x, sector.radar.y, sector.radar.height)
        azimuthal_pixel_size = sector.azimuthal_pixel_size().broadcast_like(sector.array).to_numpy()
        return cls(range=range_grid,
                   azimuth=azimuth_grid,
                   x=x_grid,
                   y=y_grid,
                   z=z_grid,
                   azimuthal_pixel_size=azimuthal_pixel_size)

    def select(self, region_indices: numpy.ndarray) -> "_SectorGrids":
        """Return the coordinates of the pixels selected by a boolean region mask, as 1D arrays."""
        return _SectorGrids(range=self.range[region_indices],
                            azimuth=self.azimuth[region_indices],
                            x=self.x[region_indices],
                            y=self.y[region_indices],
                            z=self.z[region_indices],
                            azimuthal_pixel_size=self.azimuthal_pixel_size[region_indices])


def _range_azimuth_span_ratio(region: _SectorGrids) -> float:
    """Return the ratio between the range span and the physical azimuthal span of a region."""

    span_range = region.range.max() - region.range.min()
    max_azimuth_index = numpy.argmax(region.azimuth)
    min_azimuth_index = numpy.argmin(region.azimuth)
    span_azimuth = float((region.azimuth[max_azimuth_index] - region.azimuth[min_azimuth_index]) *
                         region.azimuthal_pixel_size[[max_azimuth_index, min_azimuth_index]].mean())
    return span_range / span_azimuth if span_azimuth > 0 else float("inf")


def _pca_axis_ratio(region: _SectorGrids) -> float:
    """Return the ratio between the major and minor PCA axes of a region in Cartesian coordinates."""

    min_axis, max_axis = _get_principal_axes_length(region.x, region.y)
    return max_axis / min_axis


def _shear_group_threshold(range_: float, shear_group_settings: ShearGroupSettings) -> ShearGroupThreshold:
    """Return the rotational velocity and vorticity thresholds applying at the given range."""

    return ShearGroupThreshold(
        rotational_velocity=float(threshold_for_ranges(numpy.asarray(range_),
                                                       shear_group_settings.rotational_velocity)),
        vorticity=float(threshold_for_ranges(numpy.asarray(range_), shear_group_settings.vorticity)),
    )


def _shear_group_rank(rotational_velocity: float, vorticity: float, threshold: ShearGroupThreshold) -> float:
    """Return the rank of a shear group, measuring how far it exceeds its thresholds."""

    return numpy.average([rotational_velocity / threshold.rotational_velocity - 1, vorticity / threshold.vorticity - 1],
                         weights=[1, 0.25]) * 5


def _shear_group(dealiased_velocity: SweepSector, region_indices: numpy.ndarray, grids: _SectorGrids,
                 shear_group_metadata: ShearGroupMetadata, shear_group_settings: ShearGroupSettings) -> ShearGroup:
    """Build a single `ShearGroup` from the pixels of one labeled pattern vector region."""

    velocity = dealiased_velocity.array.data[region_indices]
    region = grids.select(region_indices)

    velocity_min_index = numpy.argmin(velocity)
    velocity_max_index = numpy.argmax(velocity)

    rotation_diameter = distance_on_sweep(range_a=region.range[velocity_min_index],
                                          azimuth_a=region.azimuth[velocity_min_index],
                                          range_b=region.range[velocity_max_index],
                                          azimuth_b=region.azimuth[velocity_max_index],
                                          elevation_deg=dealiased_velocity.elevation.elevation_deg)

    geometry = ShearGroupGeometry(
        x=region.x.mean(),
        y=region.y.mean(),
        z=region.z.mean(),
        range=region.range.mean(),
        azimuth=region.azimuth.mean(),
        area=float(region.azimuthal_pixel_size.sum() * dealiased_velocity.elevation.resolution.range),
        range_length_px=len(numpy.unique(region.range)),
        pca_axis_ratio=_pca_axis_ratio(region),
        range_azimuth_span_ratio=_range_azimuth_span_ratio(region),
        rotation_diameter=rotation_diameter,
    )

    threshold = _shear_group_threshold(geometry.range, shear_group_settings)

    rotational_velocity = (velocity[velocity_max_index] - velocity[velocity_min_index]) / 2
    vorticity = 4 * rotational_velocity / rotation_diameter

    return ShearGroup(geometry=geometry,
                      rotational_velocity=rotational_velocity,
                      vorticity=vorticity,
                      rank=_shear_group_rank(rotational_velocity, vorticity, threshold),
                      threshold=threshold,
                      metadata=shear_group_metadata)


def _shear_group_passes_thresholds(shear_group: ShearGroup, shear_group_settings: ShearGroupSettings) -> bool:
    """Return whether a shear group meets the configured rotation and size thresholds."""

    if (shear_group.rotational_velocity < shear_group.threshold.rotational_velocity
            or shear_group.vorticity < shear_group.threshold.vorticity):
        return False

    size_settings = shear_group_settings.size
    if size_settings.range_length_min_px > shear_group.geometry.range_length_px:
        return False
    if not (size_settings.length_ratio_min <= shear_group.geometry.range_azimuth_span_ratio <=
            size_settings.length_ratio_max):
        return False
    if size_settings.pca_criterion and not shear_group.geometry.pca_axis_ratio <= size_settings.length_ratio_max:
        return False
    if not (size_settings.rotation_diameter_min <= shear_group.geometry.rotation_diameter <=
            size_settings.rotation_diameter_max):
        return False
    return True
