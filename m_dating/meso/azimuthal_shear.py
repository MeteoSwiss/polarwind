import numpy
from scipy.signal import convolve2d
from scipy import ndimage
import xarray

from m_dating.data.sweep import SweepSector
from m_dating.config.meso import PreprocSettings, AzimuthalShearSettings


def _shear_correction(velocity_diff: numpy.ndarray,  nyquist: float, threshold: float, min_size: int) -> numpy.ndarray:

    sign = numpy.sign(threshold)

    anomalous_shear_mask = (sign*velocity_diff >= sign*threshold*nyquist)
    labels, _ = ndimage.label(anomalous_shear_mask)

    sizes = numpy.bincount(labels.ravel())
    labels_for_correction = sizes >= min_size

    # background must not be corrected
    labels_for_correction[0] = False
    indices_for_correction = numpy.where(labels_for_correction[labels])

    velocity_diff[indices_for_correction] -= (sign) * 2*nyquist
    return velocity_diff


def calculate_azimuthal_shear(velocity: SweepSector, shear_settings: AzimuthalShearSettings) -> SweepSector:
    """
    Calculate azimuthal shear
    """
    velocity_diff = velocity.array - velocity.array.shift(azimuth_deg=-1)

    velocity_diff_corr = _shear_correction(velocity_diff.data,
                                           velocity.elevation.nyquist,
                                           shear_settings.correction_nyquist_fraction_threshold,
                                           shear_settings.correction_min_size_px,
                                           )

    return velocity

def preprocess_dealiased_velocity(dv_sector: SweepSector, preproc_settings: PreprocSettings) -> SweepSector:
    """Apply convolution at low ranges"""
    _upper_range =  preproc_settings.convolution_upper_range
    if dv_sector.range_min > _upper_range:
        return dv_sector

    _kernel_size = preproc_settings.convolution_kernel_size_px

    # apply convolution on subset with buffer so as to correctly calculate boundaries
    short_range_mask_with_buffer = dv_sector.array.range <= _upper_range + dv_sector.elevation.resolution.range*(_kernel_size // 2)
    short_range_mask = dv_sector.array.range <= _upper_range

    short_range_subset_with_buffer = dv_sector.array.where(short_range_mask_with_buffer, drop=True)
    short_range_subset = dv_sector.array.where(short_range_mask, drop=True)

    kernel = numpy.ones([_kernel_size]*2) / _kernel_size**2
    subset_conv = xarray.apply_ufunc(convolve2d, short_range_subset_with_buffer, kernel,
                                                   kwargs={"mode": "same", "boundary": "symm"})

    dv_sector.array.loc[{'range': short_range_subset.range}] = subset_conv

    return dv_sector
