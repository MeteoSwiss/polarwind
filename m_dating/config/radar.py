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


class Radar(BaseModel):
    name: str
    x: float
    y: float
    height: float


@dataclass
class ScanStrategy:
    elevations: dict[int, Elevation]


@dataclass
class RadarNetwork:
    radars: dict[str, Radar]
