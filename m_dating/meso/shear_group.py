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

#debug
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt;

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
    range_threshold = threshold_for_ranges(ranges, settings.min_shear)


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

def _shear_group_and_ellipse_plot(x_group_centered, y_group_centered, major_axis,
                                  eigenvalues, length_range, length_azimuth, shear_group_metadata):
    """
    DEBUG plot
    Scatter + PCA ellipse in cartesian.
    Tells whether the polar and PCA criterion accept or reject the shear group
    """

    radar = shear_group_metadata.radar_name
    elevation = shear_group_metadata.elevation_id
    cell_id = shear_group_metadata.cell_id
    shear_group_id = shear_group_metadata.shear_group_id
    timestamp = datetime.strftime(shear_group_metadata.timestamp, "%Y%m%d%H%M")

    fig, ax = plt.subplots();
    ax.scatter(x_group_centered, y_group_centered)
    ax.set_aspect("equal", adjustable="box")
    angle = numpy.degrees(numpy.arctan2(major_axis[1], major_axis[0]))

    ellipse = Ellipse(
        xy=(x_group_centered.mean(), y_group_centered.mean()),
        width=2 * numpy.sqrt(eigenvalues[-1]),
        height=2 * numpy.sqrt(eigenvalues[0]),
        angle=angle,
        fill=False,
    )
    ax.add_patch(ellipse)

    polar_ratio = length_range / length_azimuth
    if 0 < polar_ratio < 1 :
        polar_ratio = 1./polar_ratio
    if polar_ratio > 3 or polar_ratio == 0:
        polar_ratio_status = 'REJECTED'
    else:
        polar_ratio_status = 'ACCEPTED'
    pca_ratio = numpy.sqrt(eigenvalues[-1]) / numpy.sqrt(eigenvalues[0])
    if pca_ratio > 3:
        pca_ratio_status = 'REJECTED'
    else:
        pca_ratio_status = 'ACCEPTED'
    text = (f"{timestamp=}, {radar=}, {elevation=}, {cell_id=}, {shear_group_id=}\n"
            f"{length_range=:.1f}, {length_azimuth=:.1f}, {polar_ratio=:.1f}, {polar_ratio_status=}\n"
            f"{pca_ratio=:.1f}, {pca_ratio_status=}")

    ax.text(0.5,1.05, text, horizontalalignment='center', transform=ax.transAxes,fontsize=6)



    plt.savefig(f'debug/shear_group_scatter_and_pca/scatter_{timestamp}_{radar}_el{elevation}_{cell_id}_{shear_group_id}.png')
    plt.close()


# TODO: unsure it is a good criterion
def _get_principal_axes_length(x_group, y_group, shear_group_metadata, length_range, length_azimuth):

    x_group_centered = x_group - x_group.mean()
    y_group_centered = y_group -y_group.mean()

    cov = numpy.cov(x_group_centered, y_group_centered)

    eigenvalues, eigenvectors = numpy.linalg.eigh(cov)

    minor_axis = eigenvectors[:, 0]
    major_axis = eigenvectors[:, -1]

    # debug
    #if shear_group_metadata.radar_name == 'L':
    #    _shear_group_and_ellipse_plot(x_group_centered, y_group_centered, major_axis,
    #                                  eigenvalues, length_range, length_azimuth,shear_group_metadata)

    return numpy.sqrt(eigenvalues[0]), numpy.sqrt(eigenvalues[-1])

    coords = numpy.column_stack((x_group_centered, y_group_centered))

    minor_projection = coords @ minor_axis
    major_projection = coords @ major_axis

    minor_length = minor_projection.max() - minor_projection.min()
    major_length = major_projection.max() - major_projection.min()

    return minor_length, major_length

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

    rotation_patch_diameter = distance_on_sweep(
        range_a=range_group[velocity_min_index],
        azimuth_a=azimuth_group[velocity_min_index],
        range_b=range_group[velocity_max_index],
        azimuth_b=azimuth_group[velocity_max_index],
        elevation_deg=dealiased_velocity.elevation.elevation_deg
    )

    area = float(azimuthal_pixel_size_group.sum() * dealiased_velocity.elevation.resolution.range)

    # Length ratio calculation in the old way, using polar coordinates
    span_range = range_group.max() - range_group.min()
    max_azimuth_index = numpy.argmax(azimuth_group)
    min_azimuth_index = numpy.argmin(azimuth_group)
    span_azimuth = float((azimuth_group[max_azimuth_index] - azimuth_group[min_azimuth_index]) * azimuthal_pixel_size_group[[max_azimuth_index, min_azimuth_index]].mean())
    range_azimuth_span_ratio = span_range / span_azimuth if span_azimuth > 0 else float("inf")

    # Length ratio calculation in Cartesian coordinates using PCA
    min_axis, max_axis = _get_principal_axes_length(x_group, y_group, shear_group_metadata, span_range, span_azimuth)
    pca_axis_ratio = max_axis / min_axis

    geometry = ShearGroupGeometry(
        x=x_group.mean(),
        y=y_group.mean(),
        z=z_group.mean(),
        range=range_group.mean(),
        azimuth=azimuth_group.mean(),
        area=area,
        pca_axis_ratio=pca_axis_ratio,
        range_azimuth_span_ratio=range_azimuth_span_ratio,
        rotation_patch_diameter=rotation_patch_diameter,
    )

    rotational_velocity = (max_velocity - min_velocity) / 2
    vorticity = 4 * rotational_velocity / rotation_patch_diameter

    return ShearGroup(geometry=geometry, rotational_velocity=rotational_velocity, vorticity=vorticity,
                      metadata=shear_group_metadata)


def _shear_group_passes_thresholds(shear_group: ShearGroup, elevation: Elevation, shear_group_settings: ShearGroupSettings) -> bool:

    rotational_velocity_threshold = float(threshold_for_ranges(numpy.asarray(shear_group.geometry.range), shear_group_settings.rotational_velocity))
    if shear_group.rotational_velocity < rotational_velocity_threshold:
        return False

    vorticity_threshold = float(threshold_for_ranges(numpy.asarray(shear_group.geometry.range), shear_group_settings.vorticity))
    if shear_group.vorticity < vorticity_threshold:
        return False

    size_settings = shear_group_settings.size
    if not (size_settings.length_ratio_min <= shear_group.geometry.range_azimuth_span_ratio <= size_settings.length_ratio_max):
        return False
    if not (shear_group.geometry.pca_axis_ratio <= size_settings.length_ratio_max):
        return False
    if not (size_settings.rotation_diameter_min <= shear_group.geometry.rotation_patch_diameter <= size_settings.rotation_diameter_max):
        return False
    return True


def calculate_shear_groups(dealiased_velocity: SweepSector, pattern_vector_mask: xarray.DataArray,
                            shear_group_settings: ShearGroupSettings, rotation_type: RotationType) -> list[ShearGroup]:


    labels, nlabels = cast(tuple[numpy.ndarray, int], ndimage.label(pattern_vector_mask))


    range_grid, azimuth_grid = numpy.meshgrid(dealiased_velocity.array.range, dealiased_velocity.array.azimuth)
    x_grid, y_grid, z_grid = sweep_to_cartesian(range_grid, azimuth_grid, dealiased_velocity.elevation.elevation_deg,
                                        dealiased_velocity.radar.x, dealiased_velocity.radar.y, dealiased_velocity.radar.height)

    shear_group_list = []
    azimuthal_pixel_size = dealiased_velocity.azimuthal_pixel_size().broadcast_like(dealiased_velocity.array).to_numpy()

    for label_id in range(1, nlabels + 1):
        region_indices = (labels == label_id)

        shear_group_metadata = ShearGroupMetadata(
            radar_name=dealiased_velocity.radar.name,
            elevation_id=dealiased_velocity.elevation.id,
            cell_id=dealiased_velocity.cell_id,
            timestamp=dealiased_velocity.timestamp,
            shear_group_id=label_id,
            rotation_type=rotation_type
        )

        shear_group = _shear_group(dealiased_velocity, region_indices, range_grid, azimuth_grid,
                                   x_grid, y_grid, z_grid, azimuthal_pixel_size,
                                   shear_group_metadata)

        if not _shear_group_passes_thresholds(shear_group, dealiased_velocity.elevation, shear_group_settings):
            continue

        #logger.debug(f"Radar {dealiased_velocity.radar.name}, elevation {dealiased_velocity.elevation.id}, shear group {label_id}: {shear_group} passes thresholds")
        shear_group_list.append(shear_group)

    return shear_group_list
