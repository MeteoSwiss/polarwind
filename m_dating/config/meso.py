from dataclasses import dataclass, field
from pydantic import BaseModel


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
    range_near: float = 20000.0
    range_far: float = 100000.0
    min_shear_near: float = 0.003
    min_shear_far: float = 0.001
    min_length_px: int = 3
    min_length: float = 1000

class ShearGroupSettings(BaseModel):
    size: float = 10

class MesoConfig(BaseModel):
    cell_mask_settings: CellMaskSettings = CellMaskSettings()
    preproc_settings: PreprocSettings = PreprocSettings()
    azimuthal_shear_settings: AzimuthalShearSettings = AzimuthalShearSettings()
    pattern_vector_settings: PatternVectorSettings = PatternVectorSettings()
    shear_group_settings: ShearGroupSettings = ShearGroupSettings()
