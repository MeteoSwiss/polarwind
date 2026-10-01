from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, ConfigDict, computed_field, field_validator, ConfigDict


class PolarResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    range: float
    azimuth: float


class Elevation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    elevation_deg: float
    resolution: PolarResolution
    nyquist: float
    range_min: float = 0
    range_max: float
    azimuth_min_deg: float = 0
    azimuth_max_deg: float = 360

    @computed_field # type: ignore[prop-decorator]
    @property
    def range_nbins(self) -> int:
        return int((self.range_max - self.range_min) // self.resolution.range)

    @computed_field # type: ignore[prop-decorator]
    @property
    def azimuth_nbins(self) -> int:
        return int((self.azimuth_max_deg - self.azimuth_min_deg) // self.resolution.azimuth)


class Radar(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    x: float
    y: float
    height: float


class RadarConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    polar_resolution: Optional[PolarResolution]
    radar_network: list[Radar] = []
    scan_strategy: list[Elevation] = []
