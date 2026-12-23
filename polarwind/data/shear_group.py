"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from dataclasses import dataclass
from datetime import datetime

import pandas

from polarwind.data.rotation import RotationType


@dataclass
class ShearGroupGeometry:
    """Describe the spatial geometry of a shear group."""
    x: float
    """Cartesian x-coordinate of the shear group centre [m]."""
    y: float
    """Cartesian y-coordinate of the shear group centre [m]."""
    z: float
    """Vertical coordinate of the shear group centre [m]."""
    range: float
    """Distance from the radar to the shear group [m]."""
    azimuth: float
    """Azimuth angle of the shear group [degrees]."""
    area: float
    """Area occupied by the shear group [m²]."""
    range_length_px: int
    """Shear group length in range direction [px]"""
    range_azimuth_span_ratio: float
    """Ratio describing the shear group's radial and azimuthal spatial spans."""
    pca_axis_ratio: float
    """Ratio between the principal-axis lengths derived from principal component analysis."""
    rotation_diameter: float
    """Diameter characterizing the spatial extent of the rotation [m]."""


@dataclass
class ShearGroupMetadata:
    """Identify a shear group and describe its detection context."""
    radar_name: str
    """Name or identifier of the radar that detected the shear group."""
    elevation_id: int
    """Identifier of the radar elevation scan."""
    cell_id: str
    """Identifier of the parent thunderstorm cell."""
    shear_group_id: str
    """Identifier of the shear group within its detection context."""
    rotation_type: RotationType
    """Classification of the detected rotation."""
    timestamp: datetime | None = None
    """Timestamp associated with the detection, or ``None`` if unavailable."""


@dataclass
class ShearGroupThreshold:
    """Store the thresholds applied to a shear-group detection."""
    rotational_velocity: float
    """Rotational-velocity threshold [m/s]."""
    vorticity: float
    """Vorticity threshold [s⁻¹]."""


@dataclass
class ShearGroup:
    """Represent a shear-group detection with its metadata and properties."""
    metadata: ShearGroupMetadata
    """Metadata identifying the detection and its context."""
    rotational_velocity: float
    """Rotational velocity measured for the shear group [m/s]."""
    vorticity: float
    """Vorticity measured for the shear group [s⁻¹]."""
    rank: float
    """Rank assigned to the shear group."""
    threshold: ShearGroupThreshold
    """Threshold values used to evaluate the detection."""
    geometry: ShearGroupGeometry
    """Spatial properties of the detected shear group."""


@dataclass
class ShearGroupEssentials:
    """Store the essential properties of a shear group for a mesocyclone object.

    Metadata such as the timestamp, cell identifier, and rotation type may
    be provided by the parent ``MesoObject`` instead.
    """
    radar_name: str
    """Name or identifier of the radar that detected the shear group."""
    elevation_id: str
    """Identifier of the radar elevation scan."""
    shear_group_id: int
    """Identifier of the shear group."""
    rotational_velocity: float
    """Rotational velocity measured for the shear group [m/s]."""
    vorticity: float
    """Vorticity measured for the shear group [s⁻¹]."""
    rank: float
    """Rank assigned to the shear group."""
    threshold: ShearGroupThreshold
    """Threshold values used to evaluate the detection."""
    geometry: ShearGroupGeometry
    """Spatial properties of the detected shear group."""


@dataclass
class ShearGroupPool:
    """Collect shear-group detections from multiple radars and elevations.

    The underlying DataFrame contains one row per shear group and is used
    for subsequent grouping and processing into ``MesoObject`` instances.
    """
    df: pandas.DataFrame
    """DataFrame containing one row per shear group and its associated properties."""

    @classmethod
    def from_shear_groups(
        cls,
        shear_groups: list[ShearGroup],
    ) -> "ShearGroupPool":
        """Create a pool from a list of shear-group detections.

        Each shear group is converted into a DataFrame record containing its
        metadata, geometry, measured properties, and detection thresholds.

        Args:
            shear_groups: Shear-group detections to include in the pool.

        Returns:
            A pool containing one DataFrame row per shear group.
        """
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
            "range_length_px": sg.geometry.range_length_px,
            "range_azimuth_span_ratio": sg.geometry.range_azimuth_span_ratio,
            "pca_axis_ratio": sg.geometry.pca_axis_ratio,
            "rotation_diameter": sg.geometry.rotation_diameter,
            "rotational_velocity": sg.rotational_velocity,
            "vorticity": sg.vorticity,
            "rank": sg.rank,
            "rotational_velocity_threshold": sg.threshold.rotational_velocity,
            "vorticity_threshold": sg.threshold.vorticity
        } for sg in shear_groups]

        return cls(pandas.DataFrame.from_records(records))

    def to_shear_group_essentials(self) -> list[ShearGroupEssentials]:
        """Convert the pool's DataFrame rows to essential shear-group objects.

        Returns:
            A list of ``ShearGroupEssentials`` instances reconstructed from
            the DataFrame rows.
        """
        return [
            ShearGroupEssentials(
                radar_name=row.radar_name,
                elevation_id=row.elevation_id,
                shear_group_id=row.shear_group_id,
                rotational_velocity=row.rotational_velocity,
                vorticity=row.vorticity,
                rank=row.rank,
                threshold=ShearGroupThreshold(
                    rotational_velocity=row.rotational_velocity_threshold,
                    vorticity=row.vorticity_threshold,
                ),
                geometry=ShearGroupGeometry(
                    x=row.x,
                    y=row.y,
                    z=row.z,
                    range=row.range,
                    azimuth=row.azimuth,
                    area=row.area,
                    range_length_px=row.range_length_px,
                    range_azimuth_span_ratio=row.range_azimuth_span_ratio,
                    pca_axis_ratio=row.pca_axis_ratio,
                    rotation_diameter=row.rotation_diameter,
                ),
            ) for row in self.df.itertuples(index=False)
        ]
