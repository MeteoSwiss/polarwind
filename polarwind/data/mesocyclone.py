"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import json

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from polarwind.data.shear_group import ShearGroupEssentials
from polarwind.data.rotation import RotationType


@dataclass
class MesoGeometry:
    """Describe the three-dimensional geometry of a mesocyclone."""

    x: float
    """Cartesian x-coordinate of the mesocyclone centre [m]."""

    y: float
    """Cartesian y-coordinate of the mesocyclone centre [m]."""

    zmin: float
    """Minimum vertical coordinate of the mesocyclone [m]."""

    zmax: float
    """Maximum vertical coordinate of the mesocyclone [m]."""

    vertical_depth: float
    """Vertical depth of the mesocyclone [m]."""

    area_mean: float
    """Mean area of the mesocyclone [m²]."""

    area_percentile: dict[float, float]
    """Mesocyclone area by percentile, with percentile levels as keys and areas [m²] as values."""

    rotation_diameter_mean: float
    """Mean rotation diameter [m]."""

    rotation_diameter_percentile: dict[float, float]
    """Rotation diameter by percentile, with percentile levels as keys and diameters [m] as values."""


@dataclass
class ShearGroupRepresentative:
    """Represent a shear group selected to characterize a mesocyclone."""

    shear_group_id: str
    """Identifier of the representative shear group."""

    rotational_velocity: float
    """Rotational velocity of the shear group [m/s]."""

    vorticity: float
    """Vorticity of the shear group [s⁻¹]."""

    area: float
    """Area of the shear group [m²]."""

    rank: float
    """Rank assigned to the shear group."""


@dataclass
class MesoObject:
    """Represent a detected mesocyclone and its associated properties."""

    timestamp: datetime
    """Timestamp associated with the mesocyclone."""

    cell_id: str
    """Identifier of the parent thunderstorm cell."""

    rotation_type: RotationType
    """Classification of the mesocyclone rotation."""

    rotational_velocity_mean: float
    """Mean rotational velocity across the mesocyclone's shear groups [m/s]."""

    rotational_velocity_percentile: dict[float, float]
    """Rotational velocity by percentile, with percentile levels as keys and velocities [m/s] as values."""

    vorticity_mean: float
    """Mean vorticity across the mesocyclone's shear groups [s⁻¹]."""

    vorticity_percentile: dict[float, float]
    """Vorticity by percentile, with percentile levels as keys and vorticities [s⁻¹] as values."""

    rank_mean: float
    """Mean rank of the mesocyclone's shear groups."""

    rank_percentile: dict[float, float]
    """Rank by percentile, with percentile levels as keys and ranks as values."""

    geometry: MesoGeometry
    """Geometric properties of the mesocyclone."""

    representatives: dict[int, ShearGroupRepresentative]
    """Representative shear groups indexed by percentile level."""

    range_min: float
    """Minimum radar range among the detections contributing to the mesocyclone [m]."""

    range_max: float
    """Maximum radar range among the detections contributing to the mesocyclone [m]."""

    n_radars: int
    """Number of radars contributing to the mesocyclone detection."""

    radars: list[str]
    """Identifiers of the radars contributing to the mesocyclone detection."""

    n_groups: int
    """Number of shear groups associated with the mesocyclone."""

    shear_groups: list[ShearGroupEssentials]
    """Essential properties of the shear groups associated with the mesocyclone."""


def _json_default(value: Any) -> Any:
    """Convert supported objects to JSON-serializable values.

    :param value: Object to convert. Supported types are ``datetime`` and
        ``RotationType``.
    :return: The ISO 8601 string representation of a ``datetime`` or the
        string value of a ``RotationType`` member.
    :raises TypeError: If the object type is not supported by this converter.
    """
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, RotationType):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def meso_objects_to_json(
    meso_objects: list[MesoObject],
    **json_kwargs: Any,
) -> str:
    """Serialize mesocyclone objects to a JSON string.

    Each ``MesoObject`` is converted to a dictionary using
    ``dataclasses.asdict``. Datetime values are serialized as ISO 8601
    strings, and ``RotationType`` members are serialized using their
    associated string values.

    :param meso_objects: Mesocyclone objects to serialize.
    :param json_kwargs: Additional keyword arguments passed to
        ``json.dumps``, such as ``indent`` or ``sort_keys``.
    :return: A JSON string representing the list of mesocyclone objects.
    :raises TypeError: If a value cannot be serialized by the JSON encoder
        or by ``_json_default``.
    """
    return json.dumps(
        [asdict(meso_object) for meso_object in meso_objects],
        default=_json_default,
        **json_kwargs,
    )
