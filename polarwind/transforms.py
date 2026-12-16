"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause

Utilities for transforming polar arrays into Cartesian coordinates and vice versa.
"""

import numpy
from numpy.typing import ArrayLike
import xarray

from scipy.ndimage import binary_dilation
from skimage.draw import polygon  # pylint: disable=no-name-in-module

from polarwind.config.cell import CellPolygon
from polarwind.config.radar import Elevation, Radar
from polarwind.data.cell import CellMask
from polarwind.data.sweep import SweepData, SweepSector


def make_cell_mask(cell_polygon: CellPolygon, resolution: float, dilate_px: int = 0) -> CellMask:
    """
    Build a Cartesian boolean mask covering a cell polygon.

    :param cell_polygon: Polygon describing the cell contour in Cartesian coordinates.
    :type cell_polygon: CellPolygon
    :param resolution: Grid resolution, in the same units as the polygon coordinates.
    :type resolution: float
    :param dilate_px: Number of pixels to dilate the mask by with 2-connectivity, defaults to 0,
    :type dilate_px: int, optional
    :return: Boolean mask of the cell on a Cartesian grid.
    :rtype: CellMask
    """

    # Set mask borders as multiples of resolution
    x_min, x_max = _axis_bounds(cell_polygon.x, resolution, dilate_px)
    y_min, y_max = _axis_bounds(cell_polygon.y, resolution, dilate_px)

    x_coords = numpy.arange(x_min + 0.5 * resolution, x_max + 0.5 * resolution, resolution)
    y_coords = numpy.arange(y_min + 0.5 * resolution, y_max + 0.5 * resolution, resolution)

    mask = _rasterize_cell_polygon(cell_polygon, x_min, y_max, resolution, x_coords, y_coords)

    if dilate_px > 0:
        structure = numpy.ones(
            (2 * dilate_px + 1, 2 * dilate_px + 1),
            dtype=bool,
        )
        mask.data = binary_dilation(mask.data, structure=structure)

    return CellMask(id=cell_polygon.id, array=mask, resolution=resolution)


def _rasterize_cell_polygon(cell_polygon: CellPolygon, x_min: float, y_max: float, resolution: float,
                            x_coords: numpy.ndarray, y_coords: numpy.ndarray) -> xarray.DataArray:
    shape = (len(y_coords), len(x_coords))

    polygon_x_index = _coord_to_index(numpy.asarray(cell_polygon.x), lower_boundary=x_min, resolution=resolution)
    polygon_y_index = _coord_to_reversed_index(numpy.asarray(cell_polygon.y),
                                               upper_boundary=y_max,
                                               resolution=resolution)

    y_index, x_index = polygon(polygon_y_index, polygon_x_index, shape=shape)

    mask = xarray.DataArray(numpy.zeros(shape, dtype=bool),
                            coords={
                                "y": y_coords[::-1],
                                "x": x_coords
                            },
                            dims=["y", "x"])
    mask.data[y_index, x_index] = True

    return mask


def cell_mask_to_sweep(cartesian_mask: CellMask, radar: Radar, elevation: Elevation,
                       max_allowed_range: float) -> SweepSector:
    """
    Project a Cartesian cell mask onto a radar sweep sector.

    :param cartesian_mask: Boolean mask of the cell on a Cartesian grid.
    :type cartesian_mask: CellMask
    :param radar: Radar station the sweep belongs to.
    :type radar: Radar
    :param elevation: Elevation of the sweep to project onto.
    :type elevation: Elevation
    :param max_allowed_range: Maximum range, beyond which the mask is considered out of range.
    :type max_allowed_range: float
    :param dilate_px: Number of pixels to pad the sweep sector by, defaults to 0.
    :type dilate_px: int, optional
    :return: Sweep sector containing the projected mask.
    :rtype: SweepSector
    """

    azimuth_min, azimuth_max, range_min, range_max = _cell_sweep_boundaries(cartesian_mask, radar, elevation)

    if range_min > max_allowed_range or range_min > elevation.range_max or range_max < elevation.range_min:
        return SweepSector(prod_name='cellmask',
                           cell_id=cartesian_mask.id,
                           array=xarray.DataArray(numpy.zeros((0, 0), dtype=bool),
                                                  coords={
                                                      "azimuth": [],
                                                      "range": []
                                                  },
                                                  dims=["azimuth", "range"]),
                           radar=radar,
                           elevation=elevation)

    azimuth_coords = numpy.arange(azimuth_min + elevation.resolution.azimuth / 2,
                                  azimuth_max + elevation.resolution.azimuth * 3 / 2, elevation.resolution.azimuth)
    range_coords = numpy.arange(range_min + elevation.resolution.range / 2,
                                range_max + elevation.resolution.range * 3 / 2, elevation.resolution.range)

    mask = _project_cartesian_mask_onto_sector(cartesian_mask, radar, elevation, azimuth_coords, range_coords)

    return SweepSector(
        prod_name='cellmask',
        array=mask,
        radar=radar,
        elevation=elevation,
        cell_id=cartesian_mask.id,
    )


def _project_cartesian_mask_onto_sector(cartesian_mask: CellMask, radar: Radar, elevation: Elevation,
                                        azimuth_coords: numpy.ndarray, range_coords: numpy.ndarray) -> xarray.DataArray:
    range_grid, azimuth_grid = numpy.meshgrid(range_coords, azimuth_coords)

    x_grid, y_grid, _ = sweep_to_cartesian(range_grid, azimuth_grid, elevation.elevation_deg, radar.x, radar.y)

    x_index = _coord_to_index(x_grid, lower_boundary=cartesian_mask.left_boundary, resolution=cartesian_mask.resolution)
    y_index = _coord_to_reversed_index(y_grid,
                                       upper_boundary=cartesian_mask.top_boundary,
                                       resolution=cartesian_mask.resolution)

    valid_indices = (x_index >= 0) & (x_index < len(cartesian_mask.array.x)) & (y_index >= 0) & (y_index < len(
        cartesian_mask.array.y))

    mask = xarray.DataArray(numpy.zeros((len(azimuth_coords), len(range_coords)), dtype=bool),
                            coords={
                                "azimuth": azimuth_coords,
                                "range": range_coords
                            },
                            dims=["azimuth", "range"])
    mask.data[numpy.where(valid_indices)] = cartesian_mask.array.data[y_index[valid_indices], x_index[valid_indices]]

    return mask


def apply_sweep_mask(sweep_data: SweepData, cell_mask: SweepSector) -> SweepSector:
    """
    Mask sweep data with a sweep sector mask, setting masked-out values to NaN.

    :param sweep_data: Sweep data to mask.
    :type sweep_data: SweepData
    :param cell_mask: Sweep sector mask to apply.
    :type cell_mask: SweepSector
    :return: Sweep sector containing the masked data.
    :rtype: SweepSector
    """

    data_sector_array = sweep_data.array.reindex(azimuth=cell_mask.array.azimuth, range=cell_mask.array.range)

    masked_indices = numpy.where(~cell_mask.array)
    data_sector_array.data[masked_indices] = numpy.nan
    return SweepSector(prod_name=sweep_data.prod_name,
                       radar=sweep_data.radar,
                       timestamp=sweep_data.timestamp,
                       elevation=sweep_data.elevation,
                       array=data_sector_array,
                       cell_id=cell_mask.cell_id)


def distance_on_sweep(range_a: float, azimuth_a: float, range_b: float, azimuth_b: float,
                      elevation_deg: float) -> float:
    """
    Calculate the distance between two points on a sweep.

    :param range_a: Range of point A, in meters.
    :type range_a: float
    :param azimuth_a: Azimuth of point A, in degrees.
    :type azimuth_a: float
    :param range_b: Range of point B, in meters.
    :type range_b: float
    :param azimuth_b: Azimuth of point B, in degrees.
    :type azimuth_b: float
    :param elevation_deg: Elevation angle of the sweep, in degrees.
    :type elevation_deg: float
    :return: Distance between the two points.
    :rtype: float
    """

    x_a, y_a, z_a = sweep_to_cartesian(range_a, azimuth_a, elevation_deg)
    x_b, y_b, z_b = sweep_to_cartesian(range_b, azimuth_b, elevation_deg)

    return float(numpy.sqrt((x_b - x_a)**2 + (y_b - y_a)**2 + (z_b - z_a)**2))


def sweep_to_cartesian(range_: float | numpy.ndarray,
                       azimuth: float | numpy.ndarray,
                       elevation_deg: float,
                       x0: float = 0,
                       y0: float = 0,
                       z0: float = 0) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """
    Convert polar coordinates (range, azimuth, elevation) to Cartesian coordinates (x, y, z).

    :param range_: Range, in meters.
    :type range_: float | numpy.ndarray
    :param azimuth: Azimuth, in degrees.
    :type azimuth: float | numpy.ndarray
    :param elevation_deg: Elevation angle, in degrees.
    :type elevation_deg: float
    :param x0: Origin x coordinate, defaults to 0.
    :type x0: float, optional
    :param y0: Origin y coordinate, defaults to 0.
    :type y0: float, optional
    :param z0: Origin z coordinate, defaults to 0.
    :type z0: float, optional
    :return: Tuple of x, y, z Cartesian coordinates.
    :rtype: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    """

    x = x0 + (range_ * numpy.sin(numpy.deg2rad(azimuth)) * numpy.cos(numpy.deg2rad(elevation_deg)))
    y = y0 + (range_ * numpy.cos(numpy.deg2rad(azimuth)) * numpy.cos(numpy.deg2rad(elevation_deg)))
    z = z0 + (range_ * numpy.sin(numpy.deg2rad(elevation_deg)))

    return x, y, z


def cartesian_to_sweep(x: numpy.ndarray,
                       y: numpy.ndarray,
                       elevation_deg: float,
                       x0: float = 0,
                       y0: float = 0) -> tuple[numpy.ndarray, numpy.ndarray]:
    """
    Convert Cartesian coordinates (x, y) to polar coordinates (range, azimuth).

    :param x: Cartesian x coordinate.
    :type x: numpy.ndarray
    :param y: Cartesian y coordinate.
    :type y: numpy.ndarray
    :param elevation_deg: Elevation angle, in degrees.
    :type elevation_deg: float
    :param x0: Origin x coordinate, defaults to 0.
    :type x0: float, optional
    :param y0: Origin y coordinate, defaults to 0.
    :type y0: float, optional
    :return: Tuple of range and azimuth polar coordinates.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """

    dx = x - x0
    dy = y - y0

    range_ = numpy.sqrt(dx**2 + dy**2) / numpy.cos(numpy.deg2rad(elevation_deg))
    azimuth = numpy.rad2deg(numpy.arctan2(dx, dy)) % 360

    return range_, azimuth


def _coord_to_index(coord: float | ArrayLike,
                    lower_boundary: float,
                    resolution: float,
                    offset: float = 0) -> numpy.ndarray:
    coord = numpy.asarray(coord)
    return ((coord - lower_boundary + offset) // resolution).astype(int)


def _coord_to_reversed_index(coord: float | ArrayLike,
                             upper_boundary: float,
                             resolution: float,
                             offset: float = 0) -> numpy.ndarray:
    coord = numpy.asarray(coord)
    return ((upper_boundary - coord - offset) // resolution).astype(int)


def _index_to_coord(index: int | ArrayLike,
                    lower_boundary: float,
                    resolution: float,
                    offset: float = 0) -> numpy.ndarray:
    index = numpy.asarray(index).astype(float)
    return index * resolution + lower_boundary + offset


def _raw_to_grid_coordinates(coord: float | ArrayLike,
                             lower_boundary: float,
                             resolution: float,
                             offset: float = 0) -> numpy.ndarray:
    return _index_to_coord(_coord_to_index(coord, lower_boundary, resolution),
                           lower_boundary,
                           resolution,
                           offset=offset)


def _axis_bounds(coords: ArrayLike, resolution: float, dilate_px: int) -> tuple[float, float]:
    coords_array = numpy.asarray(coords, dtype=float)
    axis_min = float(
        _raw_to_grid_coordinates(coords_array.min(),
                                 lower_boundary=0,
                                 resolution=resolution,
                                 offset=-dilate_px * resolution))
    axis_max = float(
        _raw_to_grid_coordinates(coords_array.max(),
                                 lower_boundary=0,
                                 resolution=resolution,
                                 offset=(1 + dilate_px) * resolution))
    return axis_min, axis_max


def _cell_sweep_boundaries(cartesian_mask: CellMask,
                           radar: Radar,
                           elevation: Elevation,
                           dilate_px: int = 0) -> tuple[float, float, float, float]:

    x_grid, y_grid = numpy.meshgrid(cartesian_mask.array.x, cartesian_mask.array.y)

    raw_range_grid, raw_azimuth_grid = cartesian_to_sweep(x_grid, y_grid, elevation.elevation_deg, radar.x, radar.y)

    mask_indices = numpy.where(cartesian_mask.array.data)

    range_min, range_max = _raw_to_grid_coordinates(numpy.asarray(
        [raw_range_grid[mask_indices].min(), raw_range_grid[mask_indices].max()]),
                                                    lower_boundary=elevation.range_min,
                                                    resolution=elevation.resolution.range)

    azimuth_min, azimuth_max = _raw_to_grid_coordinates(numpy.asarray(
        [raw_azimuth_grid[mask_indices].min(), raw_azimuth_grid[mask_indices].max()]),
                                                        lower_boundary=elevation.azimuth_min_deg,
                                                        resolution=elevation.resolution.azimuth)

    return (numpy.max([azimuth_min - dilate_px * elevation.resolution.azimuth, elevation.azimuth_min_deg]),
            numpy.min([azimuth_max + dilate_px * elevation.resolution.azimuth, elevation.azimuth_max_deg]),
            numpy.max([range_min - dilate_px * elevation.resolution.range, elevation.range_min]),
            numpy.min([range_max + dilate_px * elevation.resolution.range, elevation.range_max]))
