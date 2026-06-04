from datetime import datetime
from pydantic import BaseModel, model_validator
class CellConfig(BaseModel):
    resolution: float

class CellPolygon(BaseModel):
    id: str
    timestamp: datetime
    x: list[float]
    y: list[float]

class CellPolygonCluster(BaseModel):
    cells: dict[str, CellPolygon]

    @model_validator(mode="after")
    def check_cell_id(self):
        for cell_id, cell in self.cells.items():
            if cell_id != cell.id:
                raise ValueError(f"Error: dictionary key {cell_id} does not match cell id {cell.id}")
        return self
