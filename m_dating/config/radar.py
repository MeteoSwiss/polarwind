from datetime import datetime
import numpy
import xarray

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

class RadarNetwork(BaseModel):
    radars: dict[str, Radar]

class SweepData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    prod_name: str
    timestamp: datetime
    array: xarray.DataArray
    radar: Radar
    elevation: Elevation

    @model_validator(mode="after")
    def check_raster(self):
        if len(self.array.dims) != 2 or "azimuth_deg" not in self.array.dims or "range" not in self.array.dims:
            raise ValueError("Error: array must have dimensions 'azimuth_deg' and 'range'")
        if len(self.array.azimuth_def) != self.elevation.azimuth_nbins:
            raise ValueError("Error: array shape does not match elevation azimuth bins")
        if len(self.array.range) != self.elevation.range_nbins:
            raise ValueError("Error: array shape does not match elevation range bins")
        expected_azimuth = numpy.arange(self.elevation.azimuth_min_deg + self.elevation.resolution.azimuth_deg / 2,
                                        self.elevation.azimuth_max_deg + self.elevation.resolution.azimuth_deg / 2,
                                        self.elevation.resolution.azimuth_deg)
        expected_range = numpy.arange(self.elevation.range_min + self.elevation.resolution.range / 2,
                                        self.elevation.range_max + self.elevation.resolution.range / 2,
                                        self.elevation.resolution.range)
        if not numpy.allclose(self.array.azimuth_deg.values, expected_azimuth) or not numpy.allclose(self.array.range.values, expected_range):
                raise ValueError("Error: array coordinates do not match expected coordinates based on class attributes")
        return self

class SweepDataSector(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    prod_name: str
    array: xarray.DataArray
    radar: Radar
    elevation: Elevation
    azimuth_min_deg: float
    azimuth_max_deg: float
    range_min: float
    range_max: float

    @model_validator(mode="after")
    def check_coords(self):
        expected_azimuth = numpy.arange(self.azimuth_min_deg,
                                        self.azimuth_max_deg + 1,
                                        self.elevation.resolution.azimuth_deg)
        expected_range = numpy.arange(self.range_min,
                                        self.range_max + 1,
                                        self.elevation.resolution.range)
        if not numpy.allclose(self.array.azimuth_deg.values, expected_azimuth) or not numpy.allclose(self.array.range.values, expected_range):
                raise ValueError("Error: array coordinates do not match expected coordinates based on class attributes")

        return self

class SweepDataSectorMask(SweepDataSector):
    id: str

    @field_validator("array")
    @classmethod
    def validate_bool_mask(cls, da: xarray.DataArray) -> xarray.DataArray:
        if not numpy.issubdtype(da.dtype, numpy.bool_):
            raise ValueError(
                f"Mask must have boolean dtype, got {da.dtype}"
            )
        return da
