from datetime import datetime
from pydantic import BaseModel


class CellPolygon(BaseModel):
    id: str
    timestamp: datetime
    x: list[float]
    y: list[float]
