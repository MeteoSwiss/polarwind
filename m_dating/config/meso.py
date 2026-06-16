from dataclasses import dataclass, field
from pydantic import BaseModel


class CellMaskSettings(BaseModel):
    cartesian_mask_dilation_px: int = 2
    sector_dilation_px: int = 0


class DeliasedVelocityPreprocessorSettings(BaseModel):
    convolution_kernel_size_px: int = 3
    convolution_upper_range: float = 20000


class MesoConfig(BaseModel):
    cell_mask_settings: CellMaskSettings = CellMaskSettings()
    dealiased_velocity_preprocessor_settings: DeliasedVelocityPreprocessorSettings = DeliasedVelocityPreprocessorSettings()
