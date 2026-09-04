from dataclasses import dataclass, field
from pydantic import BaseModel, Field, model_validator


class CellMaskSettings(BaseModel):
    cartesian_mask_dilation_px: int = 2
    sector_dilation_px: int = 0


class PreprocSettings(BaseModel):
    convolution_kernel_size_px: int = 3
    convolution_upper_range: float = 20500


class AzimuthalShearSettings(BaseModel):
    correction_nyquist_fraction_threshold: float = 0.8
    correction_min_size_px: int = 3

class PatternVectorSettings(BaseModel):
    """Configuration for pattern-vector detection."""

    range_near: float = Field(
        default=20_000.0,
        gt=0,
        description="Range at which the near-range shear threshold applies [m].",
    )
    range_far: float = Field(
        default=100_000.0,
        gt=0,
        description="Range at which the far-range shear threshold applies [m].",
    )

    min_shear_near: float = Field(
        default=0.003,
        ge=0,
        description="Minimum azimuthal shear at near range [s⁻¹].",
    )
    min_shear_far: float = Field(
        default=0.001,
        ge=0,
        description="Minimum azimuthal shear at far range [s⁻¹].",
    )

    min_length_px: int = Field(
        default=3,
        ge=1,
        description="Minimum pattern-vector length [pixels].",
    )
    min_length: float = Field(
        default=1_000.0,
        ge=0,
        description="Minimum pattern-vector length [m].",
    )

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.range_near >= self.range_far:
            raise ValueError("range_near must be smaller than range_far")
        return self

class ShearGroupSettings(BaseModel):
    size: float = 10

class MesoConfig(BaseModel):
    cell_mask_settings: CellMaskSettings = CellMaskSettings()
    preproc_settings: PreprocSettings = PreprocSettings()
    azimuthal_shear_settings: AzimuthalShearSettings = AzimuthalShearSettings()
    pattern_vector_settings: PatternVectorSettings = PatternVectorSettings()
    shear_group_settings: ShearGroupSettings = ShearGroupSettings()
