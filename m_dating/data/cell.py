from dataclasses import dataclass

import xarray


@dataclass(frozen=True)
class CellMask:
    id: str
    array: xarray.DataArray
    resolution: float

    @property
    def left_boundary(self) -> float:
        return float(self.array.x.values.min() - self.resolution / 2)

    @property
    def right_boundary(self) -> float:
        return float(self.array.x.values.max() + self.resolution / 2)

    @property
    def bottom_boundary(self) -> float:
        return float(self.array.y.values.min() - self.resolution / 2)

    @property
    def top_boundary(self) -> float:
        return float(self.array.y.values.max() + self.resolution / 2)


@dataclass(frozen=True)
class CellMaskCluster:
    rasters: dict[str, CellMask]
