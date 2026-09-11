import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from m_dating.data.shear_group import ShearGroupEssentials
from m_dating.data.rotation import RotationType


@dataclass
class MesoGeometry:
    x: float
    y: float
    zmin: float
    zmax: float
    vertical_depth: float
    area: float
    rotation_patch_diameter: float


@dataclass
class MesoObject:
    timestamp: datetime
    cell_id: str
    rotation_type: RotationType
    rotational_velocity: float
    vorticity: float
    geometry: MesoGeometry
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
