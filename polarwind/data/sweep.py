from dataclasses import dataclass
from datetime import datetime
import numpy
import xarray
from typing import Self

from pydantic import BaseModel, model_validator, ConfigDict

from polarwind.config.radar import Elevation, Radar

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
    def validate_array(self) -> Self:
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

        az_res = elevation.resolution.azimuth
        r_res = elevation.resolution.range

        azimuth_coords = numpy.arange(
            elevation.azimuth_min_deg + az_res / 2,
            elevation.azimuth_max_deg + az_res / 2,
            az_res,
        )

        range_coords = numpy.arange(
            elevation.range_min + r_res / 2,
            elevation.range_max + r_res / 2,
            r_res,
        )

        # Build DataArray
        array = xarray.DataArray(input.array,
                                 dims=("azimuth", "range"),
                                 coords={
                                     "azimuth": azimuth_coords,
                                     "range": range_coords,
                                 })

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
    cell_id: str
    timestamp: datetime | None = None

    @property
    def azimuth_min_deg(self) -> float:
        return float(self.array.coords["azimuth"].values.min() - self.elevation.resolution.azimuth / 2)

    @property
    def azimuth_max_deg(self) -> float:
        return float(self.array.coords["azimuth"].values.max() + self.elevation.resolution.azimuth / 2)

    @property
    def range_min(self) -> float:
        return float(self.array.coords["range"].values.min() - self.elevation.resolution.range / 2)

    @property
    def range_max(self) -> float:
        return float(self.array.coords["range"].values.max() + self.elevation.resolution.range / 2)

    def azimuthal_pixel_size(self) -> xarray.DataArray:
        """Calculate the physical distance between adjacent pixels in azimuth."""
        return self.array.range * numpy.deg2rad(self.elevation.resolution.azimuth)
