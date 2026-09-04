import numpy
import pandas
from typing import cast
import xarray

from scipy import ndimage
from skimage.measure import regionprops

from m_dating.config.radar import Elevation
from m_dating.config.meso import PatternVectorSettings, ShearGroupSettings
from m_dating.data.sweep import SweepSector

from m_dating.transforms import sweep_to_cartesian

from m_dating.data.shear_group import ShearGroup

import logging
logger = logging.getLogger(__name__)


# TODO take care of different signs
def calculate_pattern_vector_mask(
    azimuthal_shear: SweepSector,
    elevation: Elevation,
    settings: PatternVectorSettings,
) -> xarray.DataArray:

    shear = azimuthal_shear.array

    if shear.dims[0] != shear.azimuth.name:
        raise ValueError("Azimuth dimension must be the first dimension")

    ranges = shear.range.to_numpy()

    # Set range-dependent threshold for azimuthal shear
    range_threshold = numpy.interp(
        ranges,
        [
            min(elevation.range_min, settings.range_near),
            settings.range_near,
            settings.range_far,
            max(settings.range_far, elevation.range_max),
        ],
        [
            settings.min_shear_near,
            settings.min_shear_near,
            settings.min_shear_far,
            settings.min_shear_far,
        ],
    )

    # Selct regions of high azimuthal shear based on the range-dependent threshold
    threshold_mask: numpy.ndarray = (
        shear.to_numpy() >= range_threshold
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

    azimuthal_pixel_size = azimuthal_shear.azimuthal_pixel_size()
    sizes_physical = numpy.bincount(
        labels.ravel(),
        weights=azimuthal_pixel_size.broadcast_like(azimuthal_shear.array).to_numpy().ravel(),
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


def calculate_shear_groups(dealiased_velocity: SweepSector, pattern_vector_mask: xarray.DataArray,
                           shear_group_settings: ShearGroupSettings) -> dict:

    labels, nlabels = cast(tuple[numpy.ndarray, numpy.ndarray], ndimage.label(pattern_vector_mask))

    range_grid, azimuth_grid = numpy.meshgrid(dealiased_velocity.array.range, dealiased_velocity.array.azimuth)
    x_grid, y_grid = sweep_to_cartesian(range_grid, azimuth_grid, dealiased_velocity.elevation.elevation_deg,
                                        dealiased_velocity.radar.x, dealiased_velocity.radar.y)

    for label_id in range(1, nlabels + 1):
        region_indices = (labels == label_id)

        dealiased_velocity_region = dealiased_velocity.array.data[region_indices]
        min_velocity = dealiased_velocity_region.min()
        max_velocity = dealiased_velocity_region.max()

        range_region = range_grid[region_indices]
        mean_range = range_region.mean()

        x_region = x_grid[region_indices]
        y_region = y_grid[region_indices]
        mean_x = x_region.mean()
        mean_y = y_region.mean()



    return {
        ShearGroup.size: 10
    }


# TODO: probably not the right solution
def calculate_shear_groups_vector(dealiased_velocity: xarray.DataArray, pattern_vector_mask: xarray.DataArray,
                           azimuthal_distance: xarray.DataArray, shear_group_settings: ShearGroupSettings) -> dict:

    labels, nlabels = ndimage.label(pattern_vector_mask)
    label_ids = numpy.arange(1, nlabels + 1)

    min_velocities = ndimage.minimum(dealiased_velocity.data, labels=labels, index=label_ids)
    max_velocities = ndimage.maximum(dealiased_velocity.data, labels=labels, index=label_ids)

    mean_ranges = ndimage.mean( replicate_along_dimensions(dealiased_velocity.range.data, dealiased_velocity.shape), labels=labels, index=label_ids)

    return {
        ShearGroup.size: 10
    }
