import numpy
from scipy.signal import convolve2d
import xarray

from m_dating.data.sweep import SweepSector
from m_dating.config.meso import PreprocSettings


def calculate_azimuthal_shear(velocity: SweepSector) -> SweepSector:
    """
    Calculate azimuthal shear
    """
    #TODO
    pass


def preprocess_dealiased_velocity(dv_sector: SweepSector, preproc_settings: PreprocSettings) -> SweepSector:
    """Apply convolution at low ranges"""
    if dv_sector.range_min > preproc_settings.convolution_upper_range:
        return dv_sector

    _kernel_size = preproc_settings.convolution_kernel_size_px
    _upper_range =  preproc_settings.convolution_upper_range

    # apply convolution on subset with buffer so as to have correct boundaries
    short_range_mask_with_buffer = dv_sector.array.range <= _upper_range + dv_sector.elevation.resolution.range*(_kernel_size // 2)
    short_range_mask = dv_sector.array.range <= _upper_range

    short_range_subset_with_buffer = dv_sector.array.where(short_range_mask_with_buffer, drop=True)
    short_range_subset = dv_sector.array.where(short_range_mask, drop=True)

    kernel = numpy.ones([_kernel_size]*2) / _kernel_size**2
    subset_conv = xarray.apply_ufunc(convolve2d, short_range_subset_with_buffer, kernel,
                                                   kwargs={"mode": "same", "boundary": "symm"})

    dv_sector.array.loc[{'range': short_range_subset.range}] = subset_conv

    return dv_sector
