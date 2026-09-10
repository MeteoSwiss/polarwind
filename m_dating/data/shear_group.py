from datetime import datetime
from datetime import datetime
from dataclasses import dataclass

from m_dating.data.rotation import RotationType
import pandas


@dataclass
class ShearGroupGeometry:
    x: float
    y: float
    z: float
    distance: float
    area: float
    coord_span_ratio: float
    pca_axis_ratio: float
    rotation_patch_diameter: float


@dataclass
class ShearGroupMetadata:
    radar_name: str
    elevation_id: int
    cell_id: str
    shear_group_id: int
    rotation_type: RotationType
    timestamp: datetime | None = None


@dataclass
class ShearGroup:
    geometry: ShearGroupGeometry
    metadata: ShearGroupMetadata
    rotational_velocity: float
    vorticity: float


@dataclass
class ShearGroupPool:
    """Collection of shear-group detections from different radars, elevations, and thunderstorm cells

    The underlying DataFrame contains one row per shear group and is
    used for subsequent grouping and processing into MesoObject instances.
    """

    df: pandas.DataFrame

    @classmethod
    def from_shear_groups(
        cls,
        shear_groups: list[ShearGroup],
    ) -> "ShearGroupPool":
        records = [
            {
                "radar_name": sg.metadata.radar_name,
                "elevation_id": sg.metadata.elevation_id,
                "cell_id": sg.metadata.cell_id,
                "shear_group_id": sg.metadata.shear_group_id,
                "timestamp": sg.metadata.timestamp,
                "rotation_type": sg.metadata.rotation_type.value,
                "x": sg.geometry.x,
                "y": sg.geometry.y,
                "z": sg.geometry.z,
                "distance": sg.geometry.distance,
                "area": sg.geometry.area,
                "coord_span_ratio": sg.geometry.coord_span_ratio,
                "pca_axis_ratio": sg.geometry.pca_axis_ratio,
                "rotation_patch_diameter": sg.geometry.rotation_patch_diameter,
                "rotational_velocity": sg.rotational_velocity,
                "vorticity": sg.vorticity,
            }
            for sg in shear_groups
        ]

        return cls(pandas.DataFrame.from_records(records))
