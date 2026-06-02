from datetime import datetime
import numpy
from pydantic import BaseModel, model_validator, field_validator, ConfigDict
import xarray

class CellConfig(BaseModel):
    resolution: float

class CellPolygon(BaseModel):
    id: str
    timestamp: datetime
    x: list[float]
    y: list[float]

class CellPolygonCluster(BaseModel):
    cells: dict[str, CellPolygon]

    @model_validator(mode="after")
    def check_cell_id(self):
        for cell_id, cell in self.cells.items():
            if cell_id != cell.id:
                raise ValueError(f"Error: dictionary key {cell_id} does not match cell id {cell.id}")
        return self


class CellMask(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    array: xarray.DataArray
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    resolution: float

    @field_validator("array")
    @classmethod
    def validate_bool_mask(cls, da: xarray.DataArray) -> xarray.DataArray:
        if not numpy.issubdtype(da.dtype, numpy.bool_):
            raise ValueError(
                f"Mask must have boolean dtype, got {da.dtype}"
            )
        return da

    @model_validator(mode="after")
    def check_coords(self):
        expected_x_coords = numpy.arange(self.x_min + self.resolution / 2, self.x_max + self.resolution / 2, self.resolution)
        expected_y_coords = numpy.arange(self.y_min + self.resolution / 2, self.y_max + self.resolution / 2, self.resolution)[::-1]
        if not numpy.allclose(self.array.x.values, expected_x_coords) or not numpy.allclose(self.array.y.values, expected_y_coords):
                raise ValueError("Error: array coordinates do not match expected coordinates based on class attributes")

        return self

class CellMaskCluster(BaseModel):
    rasters: dict[str, CellMask]
