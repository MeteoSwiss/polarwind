from dataclasses import dataclass
from datetime import datetime
import numpy
import xarray
from typing import Optional

from pydantic import BaseModel, model_validator, ConfigDict

from m_dating.config.radar import Elevation, Radar

import logging
logger = logging.getLogger(__name__)

class SweepDataInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prod_name: str
    timestamp: datetime
    radar: Radar
    elevation: Elevation
    array: numpy.ndarray

    @model_validator(mode="after")
    def validate(self):
        if not numpy.issubdtype(self.array.dtype, numpy.number):
            raise ValueError("Expected a numeric array")
        if self.array.ndim != 2:
            raise ValueError("Expected a 2D array")
        if self.array.shape != (self.elevation.azimuth_nbins, self.elevation.range_nbins):
            raise ValueError("Error: array shape does not match elevation azimuth bins")
        object.__setattr__(self, "array", self.array.astype(numpy.float64))
        return self

@dataclass
class SweepData:
    prod_name: str
    timestamp: datetime
    radar: Radar
    elevation: Elevation
    array: xarray.DataArray

    @classmethod
    def from_input(cls, input: SweepDataInput) -> "SweepData":
        elevation = input.elevation

        az_res = elevation.resolution.azimuth_deg
        r_res = elevation.resolution.range

        azimuth_coords = numpy.arange(
            elevation.azimuth_min_deg + az_res/2,
            elevation.azimuth_max_deg + az_res/2,
            az_res,
        )

        range_coords = numpy.arange(
            elevation.range_min + r_res/2,
            elevation.range_max + r_res/2,
            r_res,
        )

        # Build DataArray
        array = xarray.DataArray(
            input.array,
            dims=("azimuth_deg", "range"),
            coords={
                "azimuth_deg": azimuth_coords,
                "range": range_coords,
            }
        )

        return cls(
            prod_name=input.prod_name,
            radar=input.radar,
            elevation=input.elevation,
            timestamp=input.timestamp,
            array=array,
        )

@dataclass(frozen=True)
class SweepSector:
    prod_name: str
    radar: Radar
    elevation: Elevation
    array: xarray.DataArray
    cell_id: Optional[str] = None

    @property
    def azimuth_min_deg(self) -> float:
        return float(self.array.coords["azimuth_deg"].values.min() - self.elevation.resolution.azimuth_deg)

    @property
    def azimuth_max_deg(self) -> float:
        return float(self.array.coords["azimuth_deg"].values.max() + self.elevation.resolution.azimuth_deg)

    @property
    def range_min(self) -> float:
        return float(self.array.coords["range"].values.min() - self.elevation.resolution.range)

    @property
    def range_max(self) -> float:
        return float(self.array.coords["range"].values.max() + self.elevation.resolution.range)

    def azimuthal_distance(self, ndim: int = 1) -> xarray.DataArray:
        """
        Calculate physical distance between adjacent pixels in azimuthal direction
        """
        if ndim == 1:
            range_array = self.array.range
        elif ndim == 2:
            range_array = xarray.zeros_like(self.array)
            range_array.data, _ = numpy.meshgrid(self.array.range, self.array.azimuth_deg)
        else:
            logger.error("Expected number of dimension 1 or 2")

        xr = range_array*numpy.deg2rad(self.elevation.resolution.azimuth_deg)
        return xr
