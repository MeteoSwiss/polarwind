import numpy
import xarray

from scipy.ndimage import binary_dilation
from skimage.draw import polygon

from m_dating.config.cell import CellPolygon, CellMask
from m_dating.config.radar import Elevation, Radar, SweepDataSector, SweepDataSectorMask


def make_cell_mask(cell_polygon: CellPolygon, resolution: float, dilate_px: int=0) -> CellMask:

    # Set mask borders as multiples of resolution
    x_min = ((min(cell_polygon.x) // resolution) - dilate_px) * resolution
    x_max = ((max(cell_polygon.x) // resolution) + 1 + dilate_px) * resolution
    y_min = ((min(cell_polygon.y) // resolution) - dilate_px) * resolution
    y_max = ((max(cell_polygon.y) // resolution) + 1 + dilate_px) * resolution

    x_coords = numpy.arange(x_min + 0.5*resolution, x_max + 0.5*resolution, resolution)
    y_coords = numpy.arange(y_min + 0.5*resolution, y_max + 0.5*resolution, resolution)
    shape = (len(y_coords),len(x_coords))

    polygon_x = numpy.asarray(cell_polygon.x)
    polygon_y = numpy.asarray(cell_polygon.y)

    polygon_x_index = ((polygon_x - x_min) // resolution).astype(int)
    polygon_y_index = ((y_max - polygon_y) // resolution).astype(int)

    y_index, x_index = polygon(polygon_y_index, polygon_x_index, shape=shape)

    mask = xarray.DataArray(
        numpy.zeros(shape, dtype=bool),
        coords={
            "y": y_coords[::-1],
            "x": x_coords
        },
        dims=["y", "x"]
    )
    mask.data[y_index, x_index] = True

    if dilate_px > 0:
        mask.data = binary_dilation(mask.data, iterations=dilate_px)

    return CellMask(
        id = cell_polygon.id,
        array = mask,
        x_min = x_min,
        x_max = x_max,
        y_min = y_min,
        y_max = y_max,
        resolution = resolution
    )


def _raw_to_sweep_range(range, elevation):
    return ((range - elevation.range_min + elevation.resolution.range/2) // elevation.resolution.range) * elevation.resolution.range


def _raw_to_sweep_azimuth(azimuth, elevation):
    return ((azimuth - elevation.azimuth_min_deg + elevation.resolution.azimuth_deg/2) // elevation.resolution.azimuth_deg) * elevation.resolution.azimuth_deg


def _cell_sweep_boundaries(cartesian_mask: CellMask, radar: Radar, elevation: Elevation, dilate_px=0) -> tuple[float, float, float, float]:

    x_grid, y_grid = numpy.meshgrid(cartesian_mask.array.x, cartesian_mask.array.y)

    dx = x_grid - radar.x
    dy = y_grid - radar.y

    raw_range_grid = numpy.sqrt(dx**2 + dy**2)
    raw_azimuth_grid = (numpy.arctan2(dx, dy) * 180 / numpy.pi) % 360

    mask_indices = numpy.where(cartesian_mask.array.data)

    range_min, range_max = _raw_to_sweep_range(numpy.asarray([
            raw_range_grid[mask_indices].min(), raw_range_grid[mask_indices].max()]), elevation)
    azimuth_min, azimuth_max = _raw_to_sweep_azimuth(numpy.asarray([
            raw_azimuth_grid[mask_indices].min(), raw_azimuth_grid[mask_indices].max()]), elevation)

    return (
        int(numpy.max([azimuth_min - dilate_px*elevation.resolution.azimuth_deg, elevation.azimuth_min_deg])),
        int(numpy.min([azimuth_max + dilate_px*elevation.resolution.azimuth_deg, elevation.azimuth_max_deg])),
        int(numpy.max([range_min - dilate_px*elevation.resolution.range, elevation.range_min])),
        int(numpy.min([range_max + dilate_px*elevation.resolution.range, elevation.range_max]))
    )

def cell_mask_to_sweep(cartesian_mask: CellMask, radar: Radar, elevation: Elevation, dilate_px=0) -> SweepDataSectorMask:

    azimuth_min, azimuth_max, range_min, range_max = _cell_sweep_boundaries(cartesian_mask, radar, elevation, dilate_px=dilate_px)

    azimuth_coords = numpy.arange(azimuth_min, azimuth_max + 1, elevation.resolution.azimuth_deg)
    range_coords = numpy.arange(range_min, range_max + 1, elevation.resolution.range)

    range_grid, azimuth_grid = numpy.meshgrid(range_coords, azimuth_coords)

    x_grid = radar.x + range_grid * numpy.sin(numpy.deg2rad(azimuth_grid))
    y_grid = radar.y + range_grid * numpy.cos(numpy.deg2rad(azimuth_grid))

    x_index = ((x_grid - cartesian_mask.x_min) // cartesian_mask.resolution).astype(int)
    y_index = ((cartesian_mask.y_max - y_grid) // cartesian_mask.resolution).astype(int)

    valid_indices = (x_index >= 0) & (x_index < len(cartesian_mask.array.x)) & (y_index >= 0) & (y_index < len(cartesian_mask.array.y))

    mask = xarray.DataArray(
        numpy.zeros((len(azimuth_coords), len(range_coords)), dtype=bool),
        coords={
            "azimuth_deg": azimuth_coords,
            "range": range_coords
        },
        dims=["azimuth_deg", "range"]
    )
    mask.data[numpy.where(valid_indices)] = cartesian_mask.array.data[y_index[valid_indices],x_index[valid_indices]]

    return SweepDataSectorMask(
        prod_name = 'cellmask',
        id = cartesian_mask.id,
        array=mask,
        radar=radar,
        elevation=elevation,
        azimuth_min_deg=azimuth_min,
        azimuth_max_deg=azimuth_max,
        range_min=range_min,
        range_max=range_max
    )
