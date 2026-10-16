from datetime import datetime
from pydantic import BaseModel


class CellPolygon(BaseModel):
    """Represent the thunderstorm cell contour as a polygon."""

    id: str
    """Unique identifier of the cell."""

    timestamp: datetime
    """Timestamp associated with the cell."""

    x: list[float]
    """X-coordinates of the polygon vertices."""

    y: list[float]
    """Y-coordinates of the polygon vertices."""
