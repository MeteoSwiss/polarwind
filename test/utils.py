"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from polarwind.config.radar import Elevation, PolarResolution, Radar


def make_radar(name: str = "test_radar", x: float = 1.0, y: float = 2.0, height: float = 3.0) -> Radar:
    return Radar(name=name, x=x, y=y, height=height)


def make_elevation(elevation_deg: float = 0.0,
                   range_max: float = 50,
                   azimuth_max_deg: float = 360,
                   resolution_range: float = 1.0,
                   resolution_azimuth: float = 1.0) -> Elevation:
    return Elevation(id=1,
                     elevation_deg=elevation_deg,
                     resolution=PolarResolution(range=resolution_range, azimuth=resolution_azimuth),
                     nyquist=10.0,
                     range_min=0,
                     range_max=range_max,
                     azimuth_min_deg=0,
                     azimuth_max_deg=azimuth_max_deg)
