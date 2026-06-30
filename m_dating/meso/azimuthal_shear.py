import numpy
from scipy.signal import convolve2d
from scipy import ndimage
import xarray

from m_dating.data.sweep import SweepSector
from m_dating.config.meso import PreprocSettings, AzimuthalShearSettings

import matplotlib.pyplot as plt

def _shear_correction(velocity_diff: numpy.ndarray,  nyquist: float, threshold: float, min_size: int) -> numpy.ndarray:

    sign = numpy.sign(threshold)

    anomalous_shear_mask = (sign*velocity_diff >= sign*threshold*nyquist)
    labels, _ = ndimage.label(anomalous_shear_mask)

    sizes = numpy.bincount(labels.ravel())
    labels_to_correct = sizes >= min_size

    # background must not be corrected
    labels_to_correct[0] = False
    indices_to_correct = numpy.where(labels_to_correct[labels])

    velocity_diff[indices_to_correct] -= (sign) * 2*nyquist
    return velocity_diff



def calculate_azimuthal_shear(velocity: SweepSector, shear_settings: AzimuthalShearSettings) -> SweepSector:
    """
    Calculate azimuthal shear
    """
    velocity_diff_array = velocity.array - velocity.array.shift(azimuth_deg=1)

    velocity_diff_corr_array = xarray.zeros_like(velocity_diff_array)

    velocity_diff_corr_array.data = _shear_correction(velocity_diff_array.data,
                                           velocity.elevation.nyquist,
                                           shear_settings.correction_nyquist_fraction_threshold,
                                           shear_settings.correction_min_size_px,
                                           )
    velocity_diff_corr_array.data = _shear_correction(velocity_diff_corr_array.data,
                                           velocity.elevation.nyquist,
                                           -shear_settings.correction_nyquist_fraction_threshold,
                                           shear_settings.correction_min_size_px,
                                           )

    centered_difference_array = velocity_diff_corr_array.shift(azimuth_deg=-1) + velocity_diff_corr_array

    # Take care of correct legnth unit, maybe have to adapt the threshold
    azimuthal_shear = SweepSector(prod_name='AZ_SHEAR',
                                  radar = velocity.radar,
                                  elevation = velocity.elevation,
                                  array = centered_difference_array/ (2* velocity.azimuthal_distance())
    )

    #debug
    # ===========================
    arrays = {
        "vel": velocity.array,
        "vel_diff": velocity_diff_array,
        "vel_diff_corr": velocity_diff_corr_array,
        "cent_diff": centered_difference_array,
        "az_shear": azimuthal_shear.array
    }
    for key, val in arrays.items():
        val.plot()
        plt.gca().invert_yaxis()
        plt.savefig(f"debug/{velocity.radar.name}_el{velocity.elevation.id}_{key}.png")
        plt.close()
    # ===========================


    return azimuthal_shear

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

    dv_sector.array.loc[{'range': short_range_subset.range}] = subset_conv.loc[{'range': short_range_subset.range}]

    return dv_sector
