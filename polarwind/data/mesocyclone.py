import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from polarwind.data.shear_group import ShearGroupEssentials
from polarwind.data.rotation import RotationType


@dataclass
class MesoGeometry:
    x: float
    y: float
    zmin: float
    zmax: float
    vertical_depth: float
    area_mean: float
    area_percentile: dict[float, float]
    rotation_diameter_mean: float
    rotation_diameter_percentile: dict[float, float]


@dataclass
class ShearGroupRepresentative:
    shear_group_id: str
    rotational_velocity: float
    vorticity: float
    area: float
    rank: float


@dataclass
class MesoObject:
    timestamp: datetime
    cell_id: str
    rotation_type: RotationType
    rotational_velocity_mean: float
    rotational_velocity_percentile: dict[float, float]
    vorticity_mean: float
    vorticity_percentile: dict[float, float]
    rank_mean: float
    rank_percentile: dict[float, float]
    geometry: MesoGeometry
    representatives: dict[int, ShearGroupRepresentative]
    range_min: float
    range_max: float
    n_radars: int
    radars: list[str]
    n_groups: int
    shear_groups: list[ShearGroupEssentials]


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, RotationType):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def meso_objects_to_json(meso_objects: list[MesoObject], **json_kwargs: Any) -> str:
    """Serialize a list of MesoObject instances to a JSON string."""
    return json.dumps([asdict(meso_object) for meso_object in meso_objects], default=_json_default, **json_kwargs)
