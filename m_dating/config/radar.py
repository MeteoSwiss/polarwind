from dataclasses import dataclass

from pydantic import BaseModel, computed_field, model_validator, field_validator, ConfigDict

class PolarResolution(BaseModel):
    range: float
    azimuth_deg: float

class Elevation(BaseModel):
    id: int
    elevation_deg: float
    nyquist: float
    resolution: PolarResolution
    azimuth_min_deg: float
    azimuth_max_deg: float
    range_min: float
    range_max: float

    @computed_field
    @property
    def range_nbins(self) -> int:
        return int((self.range_max - self.range_min) // self.resolution.range)

    @computed_field
    @property
    def azimuth_nbins(self) -> int:
        return int((self.azimuth_max_deg - self.azimuth_min_deg) // self.resolution.azimuth_deg)

class ScanStrategy(BaseModel):
    elevations: dict[int, Elevation]

    @model_validator(mode="after")
    def check_elevation_id(self):
        for elevation_id, elevation in self.elevations.items():
            if elevation_id != elevation.id:
                raise ValueError(f"Error: dictionary key {elevation_id} does not match elevation id {elevation.id}")
        return self

class Radar(BaseModel):
    name: str
    x: float
    y: float
    height: float

@dataclass
class RadarNetwork:
    radars: dict[str, Radar]
