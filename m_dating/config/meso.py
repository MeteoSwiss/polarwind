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


class MesoConfig(BaseModel):
    cell_mask_settings: CellMaskSettings = CellMaskSettings()
    preproc_settings: PreprocSettings = PreprocSettings()
    azimuthal_shear_settings: AzimuthalShearSettings = AzimuthalShearSettings()
