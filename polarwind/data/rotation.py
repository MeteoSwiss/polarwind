"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from enum import StrEnum


class RotationType(StrEnum):
    """Direction of rotation of a shear feature (e.g. mesocyclone)."""

    CYCLONIC = "cyclonic"
    ANTICYCLONIC = "anticyclonic"
