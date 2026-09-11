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
    range: float
    azimuth: float
    area: float
    range_azimuth_span_ratio: float
    pca_axis_ratio: float
    rotation_diameter: float


@dataclass
class ShearGroupMetadata:
    radar_name: str
    elevation_id: int
    cell_id: str
    shear_group_id: str
    rotation_type: RotationType
    timestamp: datetime | None = None

@dataclass
class ShearGroupThreshold:
    rotational_velocity: float
    vorticity:float

@dataclass
class ShearGroup:
    metadata: ShearGroupMetadata
    rotational_velocity: float
    vorticity: float
    rank: float
    threshold: ShearGroupThreshold
    geometry: ShearGroupGeometry


# Used in MesoObject class, where timestamp, cell_id, rotation_type are already defined
@dataclass
class ShearGroupEssentials:
    radar_name: str
    elevation_id: str
    shear_group_id: int
    rotational_velocity: float
    vorticity: float
    rank: float
    threshold: ShearGroupThreshold
    geometry: ShearGroupGeometry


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
        records = [{
            "radar_name": sg.metadata.radar_name,
            "elevation_id": sg.metadata.elevation_id,
            "cell_id": sg.metadata.cell_id,
            "shear_group_id": sg.metadata.shear_group_id,
            "timestamp": sg.metadata.timestamp,
            "rotation_type": sg.metadata.rotation_type.value,
            "x": sg.geometry.x,
            "y": sg.geometry.y,
            "z": sg.geometry.z,
            "range": sg.geometry.range,
            "azimuth": sg.geometry.azimuth,
            "area": sg.geometry.area,
            "range_azimuth_span_ratio": sg.geometry.range_azimuth_span_ratio,
            "pca_axis_ratio": sg.geometry.pca_axis_ratio,
            "rotation_diameter": sg.geometry.rotation_diameter,
            "rotational_velocity": sg.rotational_velocity,
            "vorticity": sg.vorticity,
            "rank": sg.rank,
            "rotational_velocity_threshold" : sg.threshold.rotational_velocity,
            "vorticity_threshold": sg.threshold.vorticity
        } for sg in shear_groups]

        return cls(pandas.DataFrame.from_records(records))

    def to_shear_group_essentials(self) -> list[ShearGroupEssentials]:
        return [
            ShearGroupEssentials(
                radar_name=row.radar_name,
                elevation_id=row.elevation_id,
                shear_group_id=row.shear_group_id,
                rotational_velocity=row.rotational_velocity,
                vorticity=row.vorticity,
                rank=row.rank,
                threshold = ShearGroupThreshold(
                    rotational_velocity=row.rotational_velocity_threshold,
                    vorticity=row.vorticity_threshold
                ),
                geometry=ShearGroupGeometry(
                    x=row.x,
                    y=row.y,
                    z=row.z,
                    range=row.range,
                    azimuth=row.azimuth,
                    area=row.area,
                    range_azimuth_span_ratio=row.range_azimuth_span_ratio,
                    pca_axis_ratio=row.pca_axis_ratio,
                    rotation_diameter=row.rotation_diameter,
                ),
            ) for row in self.df.itertuples(index=False)
        ]
