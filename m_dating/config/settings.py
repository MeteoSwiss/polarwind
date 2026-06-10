from pydantic import BaseModel


class CellMaskSettings(BaseModel):
    cartesian_mask_dilation_px: int
    sector_dilation_px: int


class DeliasedVelocityPreprocessorSettings(BaseModel):
    convolution_kernel_size_px: int
    convolution_upper_range: float
