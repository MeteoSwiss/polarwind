import numpy
from pydantic import BaseModel

class CellConfig(BaseModel):
    resolution: float

class CellPolygon(BaseModel):
    id: str
    x: list[float]
    y: list[float]

class CellPolygonCluster(BaseModel):
    cells: dict[str, CellPolygon]

class CellRaster(BaseModel):
    raster: numpy.ndarray
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    resolution: float

    model_config = {
        "arbitrary_types_allowed": True
    }

class CellRasterCluster(BaseModel):
    rasters: dict[str, CellRaster]
