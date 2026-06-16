from m_dating.data.sweep import SweepData, SweepSector, SweepSectorMask
from m_dating.config.meso import DeliasedVelocityPreprocessorSettings
from m_dating.transforms import apply_sweep_mask

class RotationPatch:
    def __init__(self, dv_data: SweepData, cell_mask: SweepSectorMask):
        self.cell_mask = cell_mask



    def preprocess_dealiased_velocity(self, dv_data: SweepData):
        """Apply convolution to first 20 km in range"""
        pass
