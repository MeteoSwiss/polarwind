"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from typing import Optional, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)


class PolarResolution(BaseModel):
    """Spatial resolution of a polar radar grid."""

    model_config = ConfigDict(extra="forbid")

    range: float = Field(gt=0, description="Range resolution [m].")

    azimuth: float = Field(gt=0, description="Azimuthal resolution [degrees].")


class Elevation(BaseModel):
    """Configuration of a single radar elevation scan."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(description="Identifier of the elevation scan.")

    elevation_deg: float = Field(description="Elevation angle [degrees].")

    resolution: PolarResolution = Field(description="Range and azimuthal resolution of the radar grid.")

    nyquist: float = Field(description="Nyquist velocity [m/s].")

    range_min: float = Field(default=0, description="Lower boundary of the scan ranges [m].")

    range_max: float = Field(description="Upper boundary of the scan ranges [m].")

    azimuth_min_deg: float = Field(default=0, description="Lower boundary of the scan azimuths [degrees].")

    azimuth_max_deg: float = Field(default=360, description="Upper boundary of the scan azimuths [degrees].")

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        if self.range_min >= self.range_max:
            raise ValueError("range_min must be smaller than range_max")
        if self.azimuth_min_deg >= self.azimuth_max_deg:
            raise ValueError("azimuth_min_deg must be smaller than azimuth_max_deg")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def range_nbins(self) -> int:
        """Number of range bins in the scan."""
        return int((self.range_max - self.range_min) // self.resolution.range)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def azimuth_nbins(self) -> int:
        """Number of azimuth bins in the scan."""
        return int(
            (self.azimuth_max_deg - self.azimuth_min_deg)
            // self.resolution.azimuth
        )


class Radar(BaseModel):
    """Configuration of a weather radar."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Radar name or identifier.")

    x: float = Field(description="Radar x-coordinate in the configured Cartesian coordinate system [m].")

    y: float = Field(description="Radar y-coordinate in the configured Cartesian coordinate system [m].")

    height: float = Field(description="Radar antenna height above the reference level [m].")


class RadarConfig(BaseModel):
    """Configuration of radar resolution, network, and scan strategy."""

    model_config = ConfigDict(extra="forbid")

    polar_resolution: Optional[PolarResolution] = Field(
        default=None,
        description="Polar-grid resolution, if specified globally.",
    )

    radar_network: list[Radar] = Field(
        default_factory=list,
        description="Radars included in the network.",
    )

    scan_strategy: list[Elevation] = Field(
        default_factory=list,
        description="Elevation scans defining the radar scan strategy.",
    )
