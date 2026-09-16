import numpy
from scipy.signal import convolve2d
from scipy import ndimage
from typing import Literal

import xarray

from m_dating.data.sweep import SweepSector
from m_dating.config.meso import PreprocSettings, AzimuthalShearSettings

import matplotlib.pyplot as plt

def _shear_correction(velocity_diff: xarray.DataArray, nyquist: float, threshold: float, min_size: int) -> xarray.DataArray:

    _partial_correction = lambda _array, _threshold: _shear_correction_single_sign(_array, nyquist, _threshold, min_size)
    return xarray.DataArray(
        _partial_correction(_partial_correction(velocity_diff.data, numpy.abs(threshold)), -numpy.abs(threshold)),
        dims = velocity_diff.dims,
        coords = velocity_diff.coords
    )

def _shear_correction_single_sign(velocity_diff: numpy.ndarray, nyquist: float, threshold: float, min_size: int) -> numpy.ndarray:

    sign = numpy.sign(threshold)

    anomalous_shear_mask = (sign * velocity_diff >= sign * threshold * nyquist)
    labels, _ = ndimage.label(anomalous_shear_mask)

    sizes = numpy.bincount(labels.ravel())
    labels_to_correct = sizes >= min_size

    # background must not be corrected
    labels_to_correct[0] = False
    indices_to_correct = numpy.where(labels_to_correct[labels])

    velocity_diff[indices_to_correct] -= (sign) * 2 * nyquist
    return velocity_diff


def calculate_azimuthal_shear(velocity: SweepSector, shear_settings: AzimuthalShearSettings) -> SweepSector:
    """
    Calculate azimuthal shear applying shear correction to centered derivative
    """
    velocity_1bin_diff_array = velocity.array - velocity.array.shift(azimuth=1)
    velocity_2bin_diff_array = (velocity.array.shift(azimuth=-1) - velocity.array.shift(azimuth=1)) / 2

    velocity_1bin_diff_corr_array = _shear_correction(velocity_1bin_diff_array,
                                                 velocity.elevation.nyquist,
                                                 shear_settings.correction_nyquist_fraction_threshold,
                                                 shear_settings.correction_min_size_px)

    velocity_2bin_diff_corr_array = _shear_correction(velocity_2bin_diff_array,
                                                 velocity.elevation.nyquist,
                                                 shear_settings.correction_nyquist_fraction_threshold,
                                                 shear_settings.correction_min_size_px)


    _left = velocity_1bin_diff_corr_array
    _right = velocity_1bin_diff_corr_array.shift(azimuth=-1)

    #centered_difference_array = ((_left.fillna(0) + _right.fillna(0)) / 2).where(_left.notnull() | _right.notnull())
    centered_difference_array = (_left + _right) / 2

    # Use 2bin shear correction only when 1bin is not available
    centered_difference_array = centered_difference_array.fillna(velocity_2bin_diff_corr_array)

    # Take care of correct legnth unit, maybe have to adapt the threshold
    azimuthal_shear = SweepSector(prod_name='AZ_SHEAR',
                                  radar=velocity.radar,
                                  elevation=velocity.elevation,
                                  timestamp=velocity.timestamp,
                                  cell_id=velocity.cell_id,
                                  array=centered_difference_array / velocity.azimuthal_pixel_size())
    return azimuthal_shear


def preprocess_dealiased_velocity(dv_sector: SweepSector, preproc_settings: PreprocSettings) -> SweepSector:
    """Apply convolution at low ranges"""
    _upper_range = preproc_settings.convolution_upper_range
    if dv_sector.range_min > _upper_range:
        return dv_sector

    _kernel_size = preproc_settings.convolution_kernel_size_px

    # apply convolution on subset with buffer so as to correctly calculate boundaries
    short_range_mask_with_buffer = dv_sector.array.range <= _upper_range + dv_sector.elevation.resolution.range * (
        _kernel_size // 2)
    short_range_mask = dv_sector.array.range <= _upper_range

    short_range_subset_with_buffer = dv_sector.array.where(short_range_mask_with_buffer, drop=True)
    short_range_subset = dv_sector.array.where(short_range_mask, drop=True)

    kernel = numpy.ones([_kernel_size] * 2) / _kernel_size**2
    subset_conv = xarray.apply_ufunc(convolve2d,
                                     short_range_subset_with_buffer,
                                     kernel,
                                     kwargs={
                                         "mode": "same",
                                         "boundary": "symm"
                                     })

    dv_sector.array.loc[{'range': short_range_subset.range}] = subset_conv.loc[{'range': short_range_subset.range}]

    return dv_sector
