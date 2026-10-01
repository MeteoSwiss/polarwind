from datetime import datetime
from pydantic import BaseModel, model_validator
from typing import Self


class CellPolygon(BaseModel):
    id: str
    timestamp: datetime
    x: list[float]
    y: list[float]


class CellPolygonCluster(BaseModel):
    cells: dict[str, CellPolygon]

    @model_validator(mode="after")
    def check_cell_id(self) -> Self:
        for cell_id, cell in self.cells.items():
            if cell_id != cell.id:
                raise ValueError(f"Error: dictionary key {cell_id} does not match cell id {cell.id}")
        return self
