import numpy

from pydantic import BaseModel, computed_field, model_validator

class PolarResolution(BaseModel):
    range: float
    azimuth_deg: float

class Elevation(BaseModel):
    id: int
    elevation_deg: float
    nyquist: float
    resolution: PolarResolution
    range_nbins: int
    azimuth_nbins: int = 360
    azimuth_dim : int = 0
    range_dim: int = 1

    @computed_field
    @property
    def max_range(self) -> float:
        return self.range_nbins * self.resolution.range

class ScanStrategy(BaseModel):
    elevations: dict[int, Elevation]

class Radar(BaseModel):
    name: str
    x: float
    y: float
    height: float

class RadarNetwork(BaseModel):
    radars: dict[str, Radar]


class PolarData(Radar, Elevation):
    prod_name: str
    raster: numpy.ndarray

    model_config = {
        "arbitrary_types_allowed": True
    }

    @model_validator(mode="after")
    def check_raster(self):
        if self.raster.shape[0] != self.azimuth_nbins:
            raise ValueError("Error: raster shape does not match elevation azimuth bins")
        if self.raster.shape[1] != self.range_nbins:
            raise ValueError("Error: raster shape does not match elevation range bins")
        return self
