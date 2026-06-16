from scipy.signal import convolve2d

from m_dating.data.sweep import SweepSector
from m_dating.config.meso import MesoConfig
from m_dating.meso.azimuthal_shear import preprocess_dealiased_velocity, calculate_azimuthal_shear

import matplotlib.pyplot as plt
class RotationPatch:
    def __init__(self, dv_sector: SweepSector, meso_config: MesoConfig):
        self.dv_sector = dv_sector
        self.meso_config = meso_config


    def compute_patch(self):

        preprocessed_dv = preprocess_dealiased_velocity(self.dv_sector, self.meso_config.preproc_settings )
        self.azimuthal_shear = calculate_azimuthal_shear(preprocessed_dv)
