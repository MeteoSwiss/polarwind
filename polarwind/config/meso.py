"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""
from typing import Annotated, Self

from pydantic import Field, model_validator

from polarwind.config.base import StrictModel


class CellMaskSettings(StrictModel):
    """Settings for generating and applying cell masks."""

    cartesian_resolution: float = Field(
        default=1000.0,
        gt=0,
        description="Resolution of the Cartesian cell mask [m].",
    )

    cartesian_mask_dilation_px: int = Field(
        default=2,
        description="Dilation applied to the cell mask in Cartesian coordinates [pixels].",
    )

    max_range: float = Field(
        default=140_000.0,
        gt=0,
        description="Maximum range for cell mask application [m].",
    )


class PreprocSettings(StrictModel):
    """Settings for dealiased velocity data preprocessing."""

    convolution_kernel_size_px: int = Field(
        default=3,
        description="Size of the smoothing convolution kernel [pixels].",
    )

    convolution_upper_range: float = Field(
        default=20_500.0,
        description="Upper range below which smoothing convolution is applied [m].",
    )


class AzimuthalShearSettings(StrictModel):
    """Settings for azimuthal-shear dealiasing correction."""

    correction_nyquist_multiple_threshold: float = Field(
        default=1.0,
        ge=1.0,
        description="Multiple of the Nyquist velocity used as threshold for azimuthal-shear dealiasing correction.",
    )

    correction_min_size_px: int = Field(
        default=3,
        description="Minimum size of an anomalous shear region to be corrected [pixels].",
    )


class RangeThreshold(StrictModel):
    """Base class to define inner, near and far range."""

    range_inner: float = Field(
        default=0.0,
        ge=0,
        description="Range at which the inner-range threshold applies [m].",
    )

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
    """Base class for a threshold defined at inner, near, and far ranges."""

    inner: float = Field(ge=0, description="Threshold at inner range")

    near: float = Field(ge=0, description="Threshold at near range.")

    far: float = Field(ge=0, description="Threshold at far range.")


class PatternVectorShearThreshold(InnerNearFarThreshold):
    """Range-dependent azimuthal-shear threshold for pattern-vector identification."""

    inner: float = Field(
        default=0.001,
        ge=0,
        description="Azimuthal-shear threshold at zero range [s⁻¹].",
    )

    near: float = Field(
        default=0.003,
        ge=0,
        description="Azimuthal-shear threshold at near range [s⁻¹].",
    )

    far: float = Field(
        default=0.001,
        ge=0,
        description="Azimuthal-shear threshold at far range [s⁻¹].",
    )


class PatternVectorSettings(StrictModel):
    """Configuration for pattern-vector identification."""

    min_shear: PatternVectorShearThreshold = Field(
        default_factory=PatternVectorShearThreshold,
        description="Range-dependent azimuthal-shear threshold for pattern-vector detection.",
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


class ShearGroupRotationalVelocityThreshold(InnerNearFarThreshold):
    """Range-dependent rotational-velocity threshold for shear-group detection."""

    inner: float = Field(
        default=6,
        ge=0,
        description="Rotational-velocity threshold at zero range [m/s].",
    )

    near: float = Field(
        default=10,
        ge=0,
        description="Rotational-velocity threshold at near range [m/s].",
    )

    far: float = Field(
        default=6,
        ge=0,
        description="Rotational-velocity threshold at far range [m/s].",
    )


class ShearGroupVorticityThreshold(InnerNearFarThreshold):
    """Range-dependent vorticity threshold for shear-group detection."""

    inner: float = Field(
        default=0.006,
        ge=0,
        description="Vorticity threshold at inner range [s⁻¹].",
    )

    near: float = Field(
        default=0.01,
        ge=0,
        description="Vorticity threshold at near range [s⁻¹].",
    )

    far: float = Field(
        default=0.006,
        ge=0,
        description="Vorticity threshold at far range [s⁻¹].",
    )


class ShearGroupSizeSettings(StrictModel):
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

    range_length_min_px: int = Field(
        default = 3,
        ge=1,
        description="Minimum shear group length in range [pixels]"
    )

    length_ratio_min: float = Field(
        default=1.0 / 3.0,
        ge=0,
        le=1,
        description="Minimum length ratio (range/azimuth and/or pca axes ratio) for shear-group detection.",
    )

    length_ratio_max: float = Field(
        default=3.0,
        ge=1,
        description="Maximum length ratio (range/azimuth and/or pca axes ratio) for shear-group detection.",
    )

    pca_criterion: bool = Field(
        default=False,
        description="Whether to also require the PCA axis ratio to be at most length_ratio_max.",
    )


class ShearGroupSettings(StrictModel):
    """Settings for identifying and characterizing shear groups."""

    area: float = Field(default=10, description="Shear-group area threshold.")

    rotational_velocity: ShearGroupRotationalVelocityThreshold = Field(
        default_factory=ShearGroupRotationalVelocityThreshold,
        description="Range-dependent rotational-velocity thresholds.",
    )

    vorticity: ShearGroupVorticityThreshold = Field(
        default_factory=ShearGroupVorticityThreshold,
        description="Range-dependent vorticity thresholds.",
    )

    size: ShearGroupSizeSettings = Field(
        default_factory=ShearGroupSizeSettings,
        description="Shear-group size constraints.",
    )


class VerticalDepthThreshold(InnerNearFarThreshold):
    """Range-dependent vertical-depth threshold for mesocyclone extraction."""

    inner: float = Field(
        default=0,
        ge=0,
        description="Vertical-depth threshold at inner range [m].",
    )

    near: float = Field(
        default=3_000,
        ge=0,
        description="Vertical-depth threshold at near range [m].",
    )

    far: float = Field(
        default=1_000,
        ge=0,
        description="Vertical-depth threshold at far range [m].",
    )


class SecondRadarCriterion(RangeThreshold):
    """Criterion for requiring confirmation from a second radar."""

    near: bool = Field(
        default=True,
        description="Whether a second radar detection is required for mesocyclone candidates within the near range.",
    )


class MesoDetectionSettings(StrictModel):
    """Settings for mesocyclone detection."""

    second_radar_criterion: SecondRadarCriterion = Field(
        default_factory=SecondRadarCriterion,
        description="Range-dependent second-radar confirmation criterion.",
    )

    vertical_size_threshold: VerticalDepthThreshold = Field(
        default_factory=VerticalDepthThreshold,
        description="Range-dependent vertical-depth threshold.",
    )


class MesoObjectSettings(StrictModel):
    """Settings for mesocyclone-object property extraction."""

    shear_group_percentiles: list[Annotated[int, Field(ge=0, le=100)]] = Field(
        default_factory=lambda: [75, 90],
        description=("Percentiles (whole numbers between 0 and 100) used to extract properties such as "
                     "rotational velocity and vorticity from the shear-group pool."),
    )


class MesoOutputSettings(StrictModel):
    """Settings for serializing meso objects; they do not affect the detection."""

    include_shear_groups: bool = Field(
        default=False,
        description=("Whether to write the essential properties of each contributing shear group "
                     "alongside the aggregated meso-object properties."),
    )


class MesoConfig(StrictModel):
    """Top-level configuration for mesocyclone detection and extraction."""

    cell_mask_settings: CellMaskSettings = Field(
        default_factory=CellMaskSettings,
        description="Settings for cell-mask generation and application.",
    )

    preproc_settings: PreprocSettings = Field(
        default_factory=PreprocSettings,
        description="Radar-data preprocessing settings.",
    )

    azimuthal_shear_settings: AzimuthalShearSettings = Field(
        default_factory=AzimuthalShearSettings,
        description="Azimuthal-shear dealiasing settings.",
    )

    pattern_vector_settings: PatternVectorSettings = Field(
        default_factory=PatternVectorSettings,
        description="Pattern-vector detection settings.",
    )

    shear_group_settings: ShearGroupSettings = Field(
        default_factory=ShearGroupSettings,
        description="Shear-group detection and characterization settings.",
    )

    meso_detection_settings: MesoDetectionSettings = Field(
        default_factory=MesoDetectionSettings,
        description="Mesocyclone detection settings.",
    )

    meso_extraction_settings: MesoObjectSettings = Field(
        default_factory=MesoObjectSettings,
        description="Mesocyclone-object extraction settings.",
    )

    output_settings: MesoOutputSettings = Field(
        default_factory=MesoOutputSettings,
        description="Meso-object serialization settings, passed to meso_objects_to_json.",
    )
