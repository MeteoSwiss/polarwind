import numpy
from skimage.draw import polygon

from m_dating.config.cell import CellPolygon, CellRaster
from m_dating.config.radar import Elevation, Radar



def make_cell_raster(cell_polygon: CellPolygon, resolution, dilate_px=0) -> CellRaster:
    x_min = min(cell_polygon.x) - dilate_px*resolution
    x_max = max(cell_polygon.x) + dilate_px*resolution
    y_min = min(cell_polygon.y) - dilate_px*resolution
    y_max = max(cell_polygon.y) + dilate_px*resolution

    shape = (int((y_max - y_min) // resolution), int((x_max - x_min) // resolution))

    polygon_x = numpy.asarray(cell_polygon.x)
    polygon_y = numpy.asarray(cell_polygon.y)

    polygon_x_index = ((polygon_x- x_min) // resolution).astype(int)
    polygon_y_index = ((y_max - polygon_y) // resolution).astype(int)

    y_index, x_index = polygon(polygon_y_index, polygon_x_index, shape=shape)

    raster = numpy.zeros(shape, dtype=bool)
    raster[y_index, x_index] = True

    return CellRaster(
        raster = raster,
        x_min = x_min,
        x_max = x_max,
        y_min = y_min,
        y_max = y_max,
        resolution = resolution
    )


def cartesian_to_polar(raster: CellRaster, radar: Radar, elevation: Elevation):
    pass
