"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from datetime import datetime

import numpy
import matplotlib
import pytest

matplotlib.use("Agg")

from m_dating.config.cell import CellPolygon
from m_dating.transforms import make_cell_mask


def _make_polygon(x: list[float], y: list[float], cell_id: str = "cell1") -> CellPolygon:
    return CellPolygon(id=cell_id, timestamp=datetime.now(), x=x, y=y)


@pytest.mark.parametrize("polygon_x, polygon_y, resolution, expected_x, expected_y, expected_data", [
    pytest.param([0, 2, 2, 0], [0, 0, 2, 2],
                 1.0, [0.5, 1.5, 2.5], [2.5, 1.5, 0.5],
                 numpy.ones((3, 3), dtype=bool),
                 id="square"),
    pytest.param([0, 4, 0], [0, 0, 4],
                 2.0, [1.0, 3.0, 5.0], [5.0, 3.0, 1.0],
                 numpy.array([
                     [True, False, False],
                     [True, True, False],
                     [True, True, True],
                 ]),
                 id="triangle"),
])
def test_make_cell_mask_shapes(polygon_x, polygon_y, resolution, expected_x, expected_y, expected_data):
    """The mask grid and rasterized data should match the polygon shape and resolution."""

    cell_polygon = _make_polygon(polygon_x, polygon_y)

    cell_mask = make_cell_mask(cell_polygon, resolution=resolution)

    assert cell_mask.id == "cell1"
    assert cell_mask.resolution == resolution
    numpy.testing.assert_allclose(cell_mask.array.x.values, expected_x)
    numpy.testing.assert_allclose(cell_mask.array.y.values, expected_y)
    numpy.testing.assert_array_equal(cell_mask.array.data, expected_data)


@pytest.mark.parametrize("dilate_px", [
    pytest.param(1, id="1 px dilation"),
    pytest.param(3, id="3 px dilation")
    ])
def test_make_cell_mask_dilation(dilate_px):
    """Dilating the mask should pad the grid and grow the True region."""

    cell_polygon = _make_polygon([0, 2, 2, 0], [0, 0, 2, 2])

    cell_mask = make_cell_mask(cell_polygon, resolution=1.0, dilate_px=dilate_px)

    # Test coordinates
    expected_coords = numpy.arange(0.5 - dilate_px, 3.5 + dilate_px, 1)
    numpy.testing.assert_allclose(cell_mask.array.x.values, expected_coords)
    numpy.testing.assert_allclose(cell_mask.array.y.values, expected_coords[::-1])

    # Test boundaries
    assert cell_mask.left_boundary == 0.0 - dilate_px
    assert cell_mask.right_boundary == 3.0 + dilate_px
    assert cell_mask.bottom_boundary == 0.0 - dilate_px
    assert cell_mask.top_boundary == 3.0 + dilate_px

    # Test actual mask
    assert numpy.all(cell_mask.array.data)


def test_make_cell_mask_grid_aligned_to_resolution_multiples():
    """Grid boundaries are aligned to multiples of the resolution, regardless of polygon offset."""

    cell_polygon = _make_polygon([0.3, 2.3, 2.3, 0.3], [0.7, 0.7, 2.7, 2.7])

    cell_mask = make_cell_mask(cell_polygon, resolution=1.0)

    assert cell_mask.left_boundary % 1.0 == 0
    assert cell_mask.bottom_boundary % 1.0 == 0
