from dataclasses import dataclass, field
from pydantic import BaseModel, Field, model_validator
from typing import Self



class CellMaskSettings(BaseModel):
    cartesian_resolution: float = Field(
        default=1000.0,
        gt=0,
        description="Resolution of the Cartesian cell mask [m].",
    )
    cartesian_mask_dilation_px: int = Field(
        default=2,
        description="Dilation applied to the cell mask in Cartesian coordinates [pixels].",
    )
    sector_dilation_px: int = Field(
        default=2,
        description="Dilation applied to the cell mask in polar (sector) coordinates [pixels].",
    )
    max_range: float = Field(
        default=140_000.0,
        gt=0,
        description="Maximum range for cell mask application [m].",
    )


class PreprocSettings(BaseModel):
    convolution_kernel_size_px: int = Field(
        default=3,
        description="Size of the smoothing convolution kernel [pixels].",
    )
    convolution_upper_range: float = Field(
        default=20500,
        description="Upper range below which smoothing convolution is applied [m].",
    )


class AzimuthalShearSettings(BaseModel):
    correction_nyquist_fraction_threshold: float = Field(
        default=0.8,
        description="Fraction of the Nyquist velocity used as threshold for azimuthal-shear dealiasing correction.",
    )
    correction_min_size_px: int = Field(
        default=3,
        description="Minimum size of an anomalous shear region to be corrected [pixels].",
    )


class RangeThreshold(BaseModel):
    """Base class for a threshold that varies between an inner, near, and far range knot."""

    range_near: float = Field(
        default=20_000.0,
        gt=0,
        description="Range at which the near-range threshold applies [m].",
    )

    range_far: float = Field(
        default=100_000.0,
        gt=0,
        description="Range at which the far-range threshold applies [m].",
    )

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        if self.range_near >= self.range_far:
            raise ValueError("range_near must be smaller than range_far")
        return self


class InnerNearFarThreshold(RangeThreshold):
    """Base class for a threshold that varies between an inner, near, and far range knot."""

    inner: float = Field(ge=0, description="Threshold at inner range (< near range).")
    near: float = Field(ge=0, description="Threshold at near range.")
    far: float = Field(ge=0, description="Threshold at far range.")


class PatternVectorShearThreshold(InnerNearFarThreshold):
    """Range-dependent azimuthal shear threshold for pattern-vector detection."""

    inner: float = Field(
        default=0.001,
        ge=0,
        description="Azimuthal shear threshold at zero range [s⁻¹].",
    )

    near: float = Field(
        default=0.003,
        ge=0,
        description="Azimuthal shear threshold at near range [s⁻¹].",
    )

    far: float = Field(
        default=0.001,
        ge=0,
        description="Azimuthal shear threshold at far range [s⁻¹].",
    )


class PatternVectorSettings(BaseModel):
    """Configuration for pattern-vector detection."""

    min_shear: PatternVectorShearThreshold = PatternVectorShearThreshold()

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


class ShearGroupRotationalVelocityThreshold(InnerNearFarThreshold):
    """Range-dependent rotational velocity threshold for shear-group detection."""

    inner: float = Field(
        default=6,
        ge=0,
        description="Rotational velocity threshold at zero range [m/s].",
    )
    near: float = Field(
        default=10,
        ge=0,
        description="Rotational velocity threshold at near range [m/s].",
    )
    far: float = Field(
        default=6,
        ge=0,
        description="Rotational velocity threshold at far range [m/s].",
    )


class ShearGroupVorticityThreshold(InnerNearFarThreshold):
    """Range-dependent vorticity threshold for shear-group detection."""

    inner: float = Field(
        default=0.006,
        ge=0,
        description="Vorticity threshold at inner range (< near range) [1/s].",
    )
    near: float = Field(
        default=0.01,
        ge=0,
        description="Vorticity threshold at near range [1/s].",
    )
    far: float = Field(
        default=0.006,
        ge=0,
        description="Vorticity threshold at far range [1/s].",
    )


class ShearGroupSizeSettings(BaseModel):
    """Configuration for shear-group size thresholds."""

    rotation_diameter_min: float = Field(
        default=1_000.0,
        ge=0,
        description="Minimum rotation diameter for shear-group detection [m].",
    )
    rotation_diameter_max: float = Field(
        default=10_000.0,
        ge=0,
        description="Maximum rotation diameter for shear-group detection [m].",
    )

    length_ratio_min: float = Field(
        default=1.0 / 3.0,
        ge=0,
        description="Minimum length ratio (range/azimuth) for shear-group detection.",
    )

    length_ratio_max: float = Field(
        default=3.0,
        ge=0,
        description="Maximum length ratio (range/azimuth) for shear-group detection.",
    )


class ShearGroupSettings(BaseModel):
    area: float = Field(
        default=10,
        description="Shear group area",
    )
    rotational_velocity: ShearGroupRotationalVelocityThreshold = ShearGroupRotationalVelocityThreshold()
    vorticity: ShearGroupVorticityThreshold = ShearGroupVorticityThreshold()
    size: ShearGroupSizeSettings = ShearGroupSizeSettings()


class VerticalDepthThreshold(InnerNearFarThreshold):
    """Range-dependent vertical depth threshold for mesocyclone extraction"""

    inner: float = Field(
        default=0,
        ge=0,
        description="Vertical depth threshold at zero range [m].",
    )

    near: float = Field(
        default=3000,
        ge=0,
        description="Vertical depth threshold at near range [m].",
    )

    far: float = Field(
        default=1000,
        ge=0,
        description="Vertical depth threshold at far range [m].",
    )


class SecondRadarCriterion(RangeThreshold):
    near: bool = Field(default=True,
                       description="Whether to require a second radar detection for meso candidates within near range")


class MesoDetectionSettings(BaseModel):
    second_radar_criterion: SecondRadarCriterion = SecondRadarCriterion()
    vertical_size_threshold: VerticalDepthThreshold = VerticalDepthThreshold()


class MesoObjectSettings(BaseModel):
    shear_group_percentiles: list[float] = Field(
        default=[75, 90],
        ge=0,
        le=100,
        description="Percentile to extract properties as rotational velocity and vorticity from shear group pool")


class MesoConfig(BaseModel):
    cell_mask_settings: CellMaskSettings = CellMaskSettings()
    preproc_settings: PreprocSettings = PreprocSettings()
    azimuthal_shear_settings: AzimuthalShearSettings = AzimuthalShearSettings()
    pattern_vector_settings: PatternVectorSettings = PatternVectorSettings()
    shear_group_settings: ShearGroupSettings = ShearGroupSettings()
    meso_detection_settings: MesoDetectionSettings = MesoDetectionSettings()
    meso_extraction_settings: MesoObjectSettings = MesoObjectSettings()
