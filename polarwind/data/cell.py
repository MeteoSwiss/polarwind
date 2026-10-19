"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from dataclasses import dataclass

import xarray


@dataclass(frozen=True)
class CellMask:
    """Represent a thunderstorm cell mask on a Cartesian grid."""

    id: str
    """Unique identifier of the thunderstorm cell."""

    array: xarray.DataArray
    """Two-dimensional Boolean mask with Cartesian ``x`` and ``y`` coordinates."""

    resolution: float
    """Grid-cell resolution [m]."""

    @property
    def left_boundary(self) -> float:
        """Left boundary of the mask in Cartesian coordinates [m]."""
        return float(self.array.x.values.min() - self.resolution / 2)

    @property
    def right_boundary(self) -> float:
        """Right boundary of the mask in Cartesian coordinates [m]."""
        return float(self.array.x.values.max() + self.resolution / 2)

    @property
    def bottom_boundary(self) -> float:
        """Bottom boundary of the mask in Cartesian coordinates [m]."""
        return float(self.array.y.values.min() - self.resolution / 2)

    @property
    def top_boundary(self) -> float:
        """Top boundary of the mask in Cartesian coordinates [m]."""
        return float(self.array.y.values.max() + self.resolution / 2)
