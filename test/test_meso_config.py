"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import pytest
from pydantic import ValidationError

from polarwind.config.meso import MesoConfig, MesoObjectSettings, VerticalDepthThreshold


@pytest.mark.parametrize(
    "range_near, range_far, valid",
    [
        pytest.param(20_000.0, 100_000.0, True, id="range_near_smaller_than_range_far"),
        pytest.param(20_000.0, 20_000.0, False, id="range_near_equal_to_range_far"),
        pytest.param(100_000.0, 20_000.0, False, id="range_near_larger_than_range_far"),
    ],
)
def test_range_threshold_validates_range_near_smaller_than_range_far(range_near: float, range_far: float, valid: bool):
    """range_near must be strictly smaller than range_far, otherwise validation fails."""

    if valid:
        VerticalDepthThreshold(inner=0.0, near=1.0, far=1.0, range_near=range_near, range_far=range_far)
    else:
        with pytest.raises(ValidationError, match="range_near must be smaller than range_far"):
            VerticalDepthThreshold(inner=0.0, near=1.0, far=1.0, range_near=range_near, range_far=range_far)


@pytest.mark.parametrize(
    "percentiles, valid",
    [
        pytest.param([0, 50, 100], True, id="percentiles_within_bounds"),
        pytest.param([-1], False, id="percentile_below_zero"),
        pytest.param([100.1], False, id="percentile_above_hundred"),
        pytest.param([97.5], False, id="percentile_not_whole_number"),
    ],
)
def test_meso_object_settings_validates_percentile_bounds(percentiles: list[float], valid: bool):
    """Each shear_group_percentiles entry must lie within [0, 100]."""

    if valid:
        MesoObjectSettings(shear_group_percentiles=percentiles)
    else:
        with pytest.raises(ValidationError):
            MesoObjectSettings(shear_group_percentiles=percentiles)


def test_meso_object_settings_stores_percentiles_as_int():
    """Whole-number floats (e.g. parsed from YAML) are stored as int, so output keys match the defaults."""

    settings = MesoObjectSettings(shear_group_percentiles=[75.0, 90])

    assert settings.shear_group_percentiles == [75, 90]
    assert all(isinstance(percentile, int) for percentile in settings.shear_group_percentiles)


def test_meso_config_builds_with_defaults():
    """The full nested configuration tree can be built with no arguments."""

    MesoConfig()
