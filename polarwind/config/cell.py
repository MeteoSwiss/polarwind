"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from datetime import datetime
from pydantic import BaseModel, Field


class CellPolygon(BaseModel):
    """Represent the thunderstorm cell contour as a polygon."""

    id: str = Field(description="Unique identifier of the cell.")

    timestamp: datetime = Field(description="Timestamp associated with the cell.")

    x: list[float] = Field(description="X-coordinates of the polygon vertices.")

    y: list[float] = Field(description="Y-coordinates of the polygon vertices.")
