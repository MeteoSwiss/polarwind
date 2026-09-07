from dataclasses import dataclass

@dataclass
class ShearGroupGeometry:
    x: float
    y: float
    distance: float
    area: float
    length_ratio: float
    rotation_patch_diameter: float


@dataclass
class ShearGroup:
    geometry: ShearGroupGeometry
    rotational_velocity: float
    vorticity: float
