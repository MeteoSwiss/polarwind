from enum import StrEnum


class RotationType(StrEnum):
    """Direction of rotation of a shear feature (e.g. mesocyclone)."""

    CYCLONIC = "cyclonic"
    ANTICYCLONIC = "anticyclonic"
