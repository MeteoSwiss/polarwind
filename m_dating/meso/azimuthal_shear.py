import numpy
from scipy.signal import convolve2d
from scipy import ndimage
from typing import Literal
from dataclasses import replace

import xarray

from m_dating.data.sweep import SweepSector
from m_dating.config.meso import PreprocSettings, AzimuthalShearSettings

import matplotlib.pyplot as plt


def calculate_azimuthal_shear(velocity: SweepSector, shear_settings: AzimuthalShearSettings) -> SweepSector:
    """Calculate azimuthal shear applying shear correction to the centered derivative.

    :param velocity: Dealiased radial velocity sector.
    :param shear_settings: Settings controlling the dealiasing correction applied to the derivative.
    :return: Sector holding the azimuthal shear, in the same units as ``velocity`` per meter.
    """
    velocity_1bin_diff_array = velocity.array - velocity.array.shift(azimuth=1)
    velocity_2bin_diff_array = (velocity.array.shift(azimuth=-1) - velocity.array.shift(azimuth=1)) / 2

    velocity_1bin_diff_corr_array = _shear_correction(velocity_1bin_diff_array,
                                                 velocity.elevation.nyquist,
                                                 shear_settings.correction_nyquist_multiple_threshold,
                                                 shear_settings.correction_min_size_px)

    velocity_2bin_diff_corr_array = _shear_correction(velocity_2bin_diff_array,
                                                 velocity.elevation.nyquist,
                                                 shear_settings.correction_nyquist_multiple_threshold,
                                                 shear_settings.correction_min_size_px)

    _left = velocity_1bin_diff_corr_array
    _right = velocity_1bin_diff_corr_array.shift(azimuth=-1)

    centered_difference_array = (_left / 2 + _right / 2).where(_left.notnull() & _right.notnull())

    # Alternative derivative implementations to fill isolated gaps in the array
    # Use left derivative when right pixel is nan
    centered_difference_array = centered_difference_array.fillna((_left ).where(_left.notnull() &  _right.isnull()))

    # Use right derivative when left pixel is nan
    centered_difference_array = centered_difference_array.fillna((_right ).where(_left.isnull() &  _right.notnull()))

    # Use centered derivative with 2bins dealiasing correction when central pixel is nan
    centered_difference_array = centered_difference_array.fillna(velocity_2bin_diff_corr_array)

    # Take care of correct length unit, maybe have to adapt the threshold
    azimuthal_shear = SweepSector(prod_name='AZ_SHEAR',
                                  radar=velocity.radar,
                                  elevation=velocity.elevation,
                                  timestamp=velocity.timestamp,
                                  cell_id=velocity.cell_id,
                                  array=centered_difference_array / velocity.azimuthal_pixel_size())
    return azimuthal_shear


def preprocess_dealiased_velocity(dv_sector: SweepSector, preproc_settings: PreprocSettings) -> SweepSector:
    """Apply a smoothing convolution to the short-range bins of a dealiased velocity sector.

    :param dv_sector: Dealiased radial velocity sector.
    :param preproc_settings: Settings controlling the convolution kernel size and range cutoff.
    :return: Sector with the short-range bins smoothed; unchanged if entirely beyond the cutoff range.
    """
    _upper_range = preproc_settings.convolution_upper_range
    if dv_sector.range_min >= _upper_range:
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
    dv_sector = replace(dv_sector, array=dv_sector.array.copy())
    dv_sector.array.loc[{'range': short_range_subset.range}] = subset_conv.loc[{'range': short_range_subset.range}]

    return dv_sector


def _shear_correction(
    velocity_diff: xarray.DataArray,
    nyquist: float,
    threshold: float,
    min_size: int,
) -> xarray.DataArray:
    """Correct anomalous shear without modifying the input."""
    corrected = velocity_diff.data.copy()

    corrected = _shear_correction_single_sign(
        corrected,
        nyquist,
        numpy.abs(threshold),
        min_size,
    )
    corrected = _shear_correction_single_sign(
        corrected,
        nyquist,
        -numpy.abs(threshold),
        min_size,
    )

    return xarray.DataArray(
        corrected,
        dims=velocity_diff.dims,
        coords=velocity_diff.coords,
    )


def _shear_correction_single_sign(
    velocity_diff: numpy.ndarray,
    nyquist: float,
    threshold: float,
    min_size: int,
) -> numpy.ndarray:
    """Correct anomalous shear in-place and return the corrected array."""

    sign = numpy.sign(threshold)

    anomalous_shear_mask = (
        sign * velocity_diff > sign * threshold * nyquist
    )
    labels, _ = ndimage.label(anomalous_shear_mask)

    sizes = numpy.bincount(labels.ravel())
    component_is_large = sizes >= min_size
    component_is_large[0] = False

    correction_mask = component_is_large[labels]

    correction_order = numpy.round(
        numpy.abs(velocity_diff[correction_mask])
        / (2 * nyquist)
    )

    velocity_diff[correction_mask] -= (
        sign * correction_order * 2 * nyquist
    )

    return velocity_diff
