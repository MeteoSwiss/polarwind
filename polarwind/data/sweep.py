"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Self

import numpy
import xarray
from pydantic import BaseModel, ConfigDict, model_validator

from polarwind.config.radar import Elevation, Radar


class SweepDataInput(BaseModel):
    """Validate raw radar sweep data before conversion to an xarray object."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prod_name: str
    """Name of the radar product."""
    timestamp: datetime
    """Timestamp associated with the radar sweep."""
    radar: Radar
    """Configuration of the radar that produced the sweep."""
    elevation: Elevation
    """Configuration of the radar elevation scan."""
    array: numpy.ndarray
    """Two-dimensional numeric array with shape ``(azimuth, range)``."""

    @model_validator(mode="after")
    def validate_array(self) -> Self:
        """Validate the input array and convert it to ``numpy.float64``.

        The array must contain numeric values, have two dimensions, and
        match the azimuth and range bin counts specified by the elevation
        configuration.

        :return: The validated model instance.
        :raises ValueError: If the array is non-numeric, is not two-dimensional,
            or does not match the configured elevation dimensions.
        """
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
    """Represent a complete radar sweep with labelled array coordinates."""

    prod_name: str
    """Name of the radar product."""
    timestamp: datetime
    """Timestamp associated with the radar sweep."""
    radar: Radar
    """Configuration of the radar that produced the sweep."""
    elevation: Elevation
    """Configuration of the radar elevation scan."""
    array: xarray.DataArray
    """Two-dimensional radar data with ``azimuth`` and ``range`` coordinates."""

    @classmethod
    def from_input(cls, input_: SweepDataInput) -> "SweepData":
        """Create sweep data from validated input.

        Azimuth and range coordinates are assigned to bin centres using
        the resolution and coordinate limits in the elevation configuration.

        :param input: Validated radar sweep data and its configuration.
        :return: A sweep object containing the data as an ``xarray.DataArray``.
        """
        elevation = input_.elevation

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
        array = xarray.DataArray(
            input_.array,
            dims=("azimuth", "range"),
            coords={
                "azimuth": azimuth_coords,
                "range": range_coords,
            },
        )

        return cls(
            prod_name=input_.prod_name,
            radar=input_.radar,
            elevation=input_.elevation,
            timestamp=input_.timestamp,
            array=array,
        )


@dataclass(frozen=True)
class SweepSector:
    """Represent a radar sweep sector associated with a thunderstorm cell."""

    prod_name: str
    """Name of the radar product."""
    radar: Radar
    """Configuration of the radar that produced the sector."""
    elevation: Elevation
    """Configuration of the radar elevation scan."""
    array: xarray.DataArray
    """Sector data with ``azimuth`` and ``range`` coordinates."""
    cell_id: str
    """Identifier of the associated thunderstorm cell."""
    timestamp: datetime | None = None
    """Timestamp associated with the sector, or ``None`` if unavailable."""

    @property
    def azimuth_min_deg(self) -> float:
        """Return the minimum azimuth boundary of the sector [degrees].

        Assumes that azimuth coordinates represent bin centres.

        :return: Minimum azimuth boundary in degrees.
        """
        return float(
            self.array.coords["azimuth"].values.min()
            - self.elevation.resolution.azimuth / 2
        )

    @property
    def azimuth_max_deg(self) -> float:
        """Return the maximum azimuth boundary of the sector [degrees].

        Assumes that azimuth coordinates represent bin centres.

        :return: Maximum azimuth boundary in degrees.
        """
        return float(
            self.array.coords["azimuth"].values.max()
            + self.elevation.resolution.azimuth / 2
        )

    @property
    def range_min(self) -> float:
        """Return the minimum range boundary of the sector [m].

        Assumes that range coordinates represent bin centres.

        :return: Minimum range boundary in metres.
        """
        return float(
            self.array.coords["range"].values.min()
            - self.elevation.resolution.range / 2
        )

    @property
    def range_max(self) -> float:
        """Return the maximum range boundary of the sector [m].

        Assumes that range coordinates represent bin centres.

        :return: Maximum range boundary in metres.
        """
        return float(
            self.array.coords["range"].values.max()
            + self.elevation.resolution.range / 2
        )

    def azimuthal_pixel_size(self) -> xarray.DataArray:
        """Calculate the physical pixel width in the azimuthal direction.

        The width depends on the distance from the radar and the angular
        resolution. It is calculated for each range coordinate.

        :return: Pixel width in metres as a function of range.
        """
        return self.array.range * numpy.deg2rad(self.elevation.resolution.azimuth)
