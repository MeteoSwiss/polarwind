"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import pytest
from pydantic import ValidationError

from m_dating.config.radar import Elevation, PolarResolution, Radar, RadarConfig


def test_polar_resolution_rejects_extra_fields():
    """Extra fields should be rejected because the model forbids them."""

    with pytest.raises(ValidationError):
        PolarResolution(range=1.0, azimuth=1.0, extra_field=1.0)


@pytest.mark.parametrize("range_, azimuth, valid", [
    pytest.param(1.0, 1.0, True, id="positive_resolution"),
    pytest.param(0.0, 1.0, False, id="zero_range_resolution"),
    pytest.param(1.0, 0.0, False, id="zero_azimuth_resolution"),
    pytest.param(-1.0, 1.0, False, id="negative_range_resolution"),
])
def test_polar_resolution_requires_positive_values(range_: float, azimuth: float, valid: bool):
    """range and azimuth resolution must be strictly positive."""

    if valid:
        PolarResolution(range=range_, azimuth=azimuth)
    else:
        with pytest.raises(ValidationError):
            PolarResolution(range=range_, azimuth=azimuth)


def test_elevation_defaults():
    """Elevation should apply its default range_min, azimuth_min_deg and azimuth_max_deg."""

    elevation = Elevation(id=1,
                          elevation_deg=0.5,
                          resolution=PolarResolution(range=1.0, azimuth=1.0),
                          nyquist=10.0,
                          range_max=50)

    assert elevation.range_min == 0
    assert elevation.azimuth_min_deg == 0
    assert elevation.azimuth_max_deg == 360


@pytest.mark.parametrize("range_min, range_max, resolution_range, expected_nbins", [
    pytest.param(0, 50, 1.0, 50, id="even division"),
    pytest.param(0, 50, 3.0, 16, id="rounds down to the nearest bin"),
    pytest.param(10, 50, 2.0, 20, id="non-zero range_min"),
])
def test_elevation_range_nbins(range_min, range_max, resolution_range, expected_nbins):
    """range_nbins should be the integer number of range bins between range_min and range_max."""

    elevation = Elevation(id=1,
                          elevation_deg=0.0,
                          resolution=PolarResolution(range=resolution_range, azimuth=1.0),
                          nyquist=10.0,
                          range_min=range_min,
                          range_max=range_max)

    assert elevation.range_nbins == expected_nbins


@pytest.mark.parametrize("azimuth_min_deg, azimuth_max_deg, resolution_azimuth, expected_nbins", [
    pytest.param(0, 360, 1.0, 360, id="full circle at 1 degree resolution"),
    pytest.param(0, 360, 7.0, 51, id="rounds down to the nearest bin"),
    pytest.param(30, 330, 2.0, 150, id="non-zero azimuth_min_deg"),
])
def test_elevation_azimuth_nbins(azimuth_min_deg, azimuth_max_deg, resolution_azimuth, expected_nbins):
    """azimuth_nbins should be the integer number of azimuth bins between azimuth_min_deg and azimuth_max_deg."""

    elevation = Elevation(id=1,
                          elevation_deg=0.0,
                          resolution=PolarResolution(range=1.0, azimuth=resolution_azimuth),
                          nyquist=10.0,
                          range_max=50,
                          azimuth_min_deg=azimuth_min_deg,
                          azimuth_max_deg=azimuth_max_deg)

    assert elevation.azimuth_nbins == expected_nbins


def test_elevation_rejects_extra_fields():
    """Extra fields should be rejected because the model forbids them."""

    with pytest.raises(ValidationError):
        Elevation(id=1,
                  elevation_deg=0.0,
                  resolution=PolarResolution(range=1.0, azimuth=1.0),
                  nyquist=10.0,
                  range_max=50,
                  extra_field=1.0)


def test_elevation_requires_range_max():
    """range_max has no default and must be provided."""

    with pytest.raises(ValidationError):
        Elevation(id=1, elevation_deg=0.0, resolution=PolarResolution(range=1.0, azimuth=1.0), nyquist=10.0)


@pytest.mark.parametrize("range_min, range_max, valid", [
    pytest.param(0, 50, True, id="range_min_smaller_than_range_max"),
    pytest.param(50, 50, False, id="range_min_equal_to_range_max"),
    pytest.param(60, 50, False, id="range_min_larger_than_range_max"),
])
def test_elevation_validates_range_min_smaller_than_range_max(range_min: float, range_max: float, valid: bool):
    """range_min must be strictly smaller than range_max."""

    if valid:
        Elevation(id=1,
                  elevation_deg=0.0,
                  resolution=PolarResolution(range=1.0, azimuth=1.0),
                  nyquist=10.0,
                  range_min=range_min,
                  range_max=range_max)
    else:
        with pytest.raises(ValidationError, match="range_min must be smaller than range_max"):
            Elevation(id=1,
                      elevation_deg=0.0,
                      resolution=PolarResolution(range=1.0, azimuth=1.0),
                      nyquist=10.0,
                      range_min=range_min,
                      range_max=range_max)


@pytest.mark.parametrize("azimuth_min_deg, azimuth_max_deg, valid", [
    pytest.param(0, 360, True, id="azimuth_min_smaller_than_azimuth_max"),
    pytest.param(30, 30, False, id="azimuth_min_equal_to_azimuth_max"),
    pytest.param(40, 30, False, id="azimuth_min_larger_than_azimuth_max"),
])
def test_elevation_validates_azimuth_min_smaller_than_azimuth_max(azimuth_min_deg: float, azimuth_max_deg: float,
                                                                  valid: bool):
    """azimuth_min_deg must be strictly smaller than azimuth_max_deg."""

    if valid:
        Elevation(id=1,
                  elevation_deg=0.0,
                  resolution=PolarResolution(range=1.0, azimuth=1.0),
                  nyquist=10.0,
                  range_max=50,
                  azimuth_min_deg=azimuth_min_deg,
                  azimuth_max_deg=azimuth_max_deg)
    else:
        with pytest.raises(ValidationError, match="azimuth_min_deg must be smaller than azimuth_max_deg"):
            Elevation(id=1,
                      elevation_deg=0.0,
                      resolution=PolarResolution(range=1.0, azimuth=1.0),
                      nyquist=10.0,
                      range_max=50,
                      azimuth_min_deg=azimuth_min_deg,
                      azimuth_max_deg=azimuth_max_deg)


def test_radar_fields():
    """Radar should store its name and Cartesian position fields as given."""

    radar = Radar(name="test_radar", x=1.0, y=2.0, height=3.0)

    assert radar.name == "test_radar"
    assert radar.x == 1.0
    assert radar.y == 2.0
    assert radar.height == 3.0


def test_radar_rejects_extra_fields():
    """Extra fields should be rejected because the model forbids them."""

    with pytest.raises(ValidationError):
        Radar(name="test_radar", x=1.0, y=2.0, height=3.0, extra_field=1.0)


def test_radar_config_defaults():
    """RadarConfig should default to empty radar_network and scan_strategy lists."""

    config = RadarConfig(polar_resolution=PolarResolution(range=1.0, azimuth=1.0))

    assert config.radar_network == []
    assert config.scan_strategy == []


def test_radar_config_allows_none_polar_resolution():
    """polar_resolution is Optional and should accept None."""

    config = RadarConfig(polar_resolution=None)

    assert config.polar_resolution is None


def test_radar_config_with_network_and_scan_strategy():
    """RadarConfig should store the provided radar_network and scan_strategy lists."""

    radar = Radar(name="test_radar", x=1.0, y=2.0, height=3.0)
    elevation = Elevation(id=1,
                          elevation_deg=0.0,
                          resolution=PolarResolution(range=1.0, azimuth=1.0),
                          nyquist=10.0,
                          range_max=50)

    config = RadarConfig(polar_resolution=PolarResolution(range=1.0, azimuth=1.0),
                         radar_network=[radar],
                         scan_strategy=[elevation])

    assert config.radar_network == [radar]
    assert config.scan_strategy == [elevation]


def test_radar_config_rejects_extra_fields():
    """Extra fields should be rejected because the model forbids them."""

    with pytest.raises(ValidationError):
        RadarConfig(polar_resolution=PolarResolution(range=1.0, azimuth=1.0), extra_field=1.0)
