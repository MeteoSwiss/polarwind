import numpy
import xarray

from scipy.ndimage import binary_dilation
from skimage.draw import polygon

from m_dating.config.cell import CellPolygon, CellMask
from m_dating.config.radar import Elevation, Radar, SweepDataSectorMask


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


def cell_mask_to_sweep(cartesian_mask: CellMask, radar: Radar, elevation: Elevation) -> SweepDataSectorMask:

    x_grid, y_grid = numpy.meshgrid(cartesian_mask.array.x, cartesian_mask.array.y)

    dx = x_grid - radar.x
    dy = y_grid - radar.y

    raw_range_grid = numpy.sqrt(dx**2 + dy**2)
    raw_azimuth_grid = (numpy.arctan2(dx, dy) * 180 / numpy.pi) % 360

    range_index = ((raw_range_grid - elevation.range_min) // elevation.resolution.range).astype(int)
    azimuth_index = ((raw_azimuth_grid - elevation.azimuth_min_deg) // elevation.resolution.azimuth_deg).astype(int)

    valid_indices = (range_index >= 0) & (range_index < elevation.range_nbins) & (azimuth_index >= 0) & (azimuth_index < elevation.azimuth_nbins)

    min_range_index = range_index[valid_indices].min()
    min_azimuth_index = azimuth_index[valid_indices].min()

    range_sector_index = range_index[valid_indices] - min_range_index
    azimuth_sector_index = azimuth_index[valid_indices] - min_azimuth_index

    sector_range_nbins = range_sector_index.max() + 1
    sector_azimuth_nbins = azimuth_sector_index.max() + 1

    azimuth_coords = numpy.arange(elevation.azimuth_min_deg + min_azimuth_index * elevation.resolution.azimuth_deg,
                             elevation.azimuth_min_deg + (min_azimuth_index + sector_azimuth_nbins) * elevation.resolution.azimuth_deg,
                             elevation.resolution.azimuth_deg)
    range_coords = numpy.arange(elevation.range_min + min_range_index * elevation.resolution.range,
                             elevation.range_min + (min_range_index + sector_range_nbins) * elevation.resolution.range,
                             elevation.resolution.range)

    mask = xarray.DataArray(
        numpy.zeros((sector_azimuth_nbins, sector_range_nbins), dtype=bool),
        coords={
            "azimuth_deg": azimuth_coords,
            "range": range_coords
        },
        dims=["azimuth_deg", "range"]
    )
    mask.data[azimuth_sector_index, range_sector_index] = True

    return SweepDataSectorMask(
        prod_name = 'cellmask',
        id = cartesian_mask.id,
        array= mask,
        radar=radar,
        elevation=elevation,
        azimuth_min_deg=azimuth_coords[0],
        azimuth_max_deg=azimuth_coords[-1],
        range_min=range_coords[0],
        range_max=range_coords[-1]
    )
