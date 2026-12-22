"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause

Toy example: run the mesocyclone detection on artificial data.

Two radars observe a synthetic cyclonic vortex (a Rankine vortex embedded in a uniform
environmental wind) with five elevations each. Two thunderstorm cells are given: one contains
the vortex, the other only contains the environmental wind. The expected outcome is a single
cyclonic mesocyclone, seen by both radars, in the first cell.

The radar configuration is defined in this script (the same configuration is available as YAML in
config/radar_toy.yaml); the mesocyclone settings are the library defaults.
The detected mesocyclones are logged and printed to stdout as JSON.

With polarwind installed, copy this script and run::

    python toy_detect_mesocyclones.py > mesocyclones.json
"""

import logging
from collections.abc import Iterator
from datetime import datetime

import numpy

from polarwind.config.cell import CellPolygon
from polarwind.config.meso import MesoConfig
from polarwind.config.radar import Elevation, PolarResolution, Radar, RadarConfig
from polarwind.data.mesocyclone import meso_objects_to_json
from polarwind.data.sweep import SweepDataInput
from polarwind.meso.mesocyclone import detect_mesocyclones
from polarwind.transforms import sweep_to_cartesian

logging.basicConfig(level=logging.INFO)
logging.getLogger("polarwind").setLevel(logging.DEBUG)
logger = logging.getLogger(__name__)

TIMESTAMP = datetime(2026, 6, 9, 19, 0)

# ---------------------------------------------------------------------------------------------------------------------
# Radar configuration (local Cartesian coordinates, metres)
# ---------------------------------------------------------------------------------------------------------------------

RESOLUTION = PolarResolution(range=500.0, azimuth=1.0)

RADAR_CONFIG = RadarConfig(
    polar_resolution=RESOLUTION,
    radar_network=[
        Radar(name="A", x=0.0, y=0.0, height=500.0),
        Radar(name="B", x=60_000.0, y=0.0, height=800.0),
    ],
    # The data generated below is already dealiased: the Nyquist velocities are only used by the
    # azimuthal-shear correction, so they are set high enough not to interfere with the vortex.
    scan_strategy=[
        Elevation(id=1, elevation_deg=0.5, resolution=RESOLUTION, nyquist=16.5, range_max=120_000.0),
        Elevation(id=2, elevation_deg=1.5, resolution=RESOLUTION, nyquist=16.5, range_max=120_000.0),
        Elevation(id=3, elevation_deg=2.5, resolution=RESOLUTION, nyquist=20.625, range_max=120_000.0),
        Elevation(id=4, elevation_deg=4.0, resolution=RESOLUTION, nyquist=20.625, range_max=100_000.0),
        Elevation(id=5, elevation_deg=6.0, resolution=RESOLUTION, nyquist=20.625, range_max=100_000.0),
    ],
)

# ---------------------------------------------------------------------------------------------------------------------
# Synthetic atmosphere
# ---------------------------------------------------------------------------------------------------------------------

# Cyclonic (counter-clockwise) Rankine vortex, extending vertically through all elevations.
VORTEX_X = 30_000.0
VORTEX_Y = 30_000.0
VORTEX_CORE_RADIUS = 2_000.0  # [m]
VORTEX_MAX_TANGENTIAL_WIND = 20.0  # [m/s]

# Uniform environmental wind, blowing towards the north-east.
ENVIRONMENT_U = 8.0  # eastward component [m/s]
ENVIRONMENT_V = 5.0  # northward component [m/s]

NOISE_STD = 0.5  # [m/s]


def wind_field(x: numpy.ndarray, y: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the horizontal wind components (u, v) of the synthetic atmosphere at the given points."""

    dx = x - VORTEX_X
    dy = y - VORTEX_Y
    r = numpy.hypot(dx, dy)

    # Rankine profile: solid-body rotation inside the core, 1/r decay outside.
    tangential_wind = numpy.where(r <= VORTEX_CORE_RADIUS, VORTEX_MAX_TANGENTIAL_WIND * r / VORTEX_CORE_RADIUS,
                                  VORTEX_MAX_TANGENTIAL_WIND * VORTEX_CORE_RADIUS / numpy.maximum(r, 1.0))

    # Counter-clockwise tangential direction is (-dy, dx) / r.
    safe_r = numpy.maximum(r, 1.0)
    u = ENVIRONMENT_U - tangential_wind * dy / safe_r
    v = ENVIRONMENT_V + tangential_wind * dx / safe_r
    return u, v


def synthetic_radial_velocity(radar: Radar, elevation: Elevation, rng: numpy.random.Generator) -> numpy.ndarray:
    """Build a dealiased radial velocity sweep of shape (azimuth, range), positive away from the radar."""

    azimuths = numpy.arange(elevation.azimuth_nbins) * elevation.resolution.azimuth + elevation.azimuth_min_deg
    azimuths += elevation.resolution.azimuth / 2
    ranges = numpy.arange(elevation.range_nbins) * elevation.resolution.range + elevation.range_min
    ranges += elevation.resolution.range / 2

    range_grid, azimuth_grid = numpy.meshgrid(ranges, azimuths)
    x, y, _ = sweep_to_cartesian(range_grid, azimuth_grid, elevation.elevation_deg, radar.x, radar.y, radar.height)

    u, v = wind_field(x, y)

    azimuth_rad = numpy.deg2rad(azimuth_grid)
    radial_velocity = (u * numpy.sin(azimuth_rad) + v * numpy.cos(azimuth_rad)) * numpy.cos(
        numpy.deg2rad(elevation.elevation_deg))

    return radial_velocity + rng.normal(0.0, NOISE_STD, radial_velocity.shape)


def synthetic_sweeps(radar_config: RadarConfig, rng: numpy.random.Generator) -> Iterator[SweepDataInput]:
    """Yield one synthetic dealiased velocity sweep per radar and elevation."""

    for radar in radar_config.radar_network:
        for elevation in radar_config.scan_strategy:
            yield SweepDataInput(prod_name="DV",
                                 timestamp=TIMESTAMP,
                                 radar=radar,
                                 elevation=elevation,
                                 array=synthetic_radial_velocity(radar, elevation, rng))


def circular_cell(cell_id: str, x_center: float, y_center: float, radius: float, n_vertices: int = 24) -> CellPolygon:
    """Build a circular thunderstorm cell polygon."""

    angles = numpy.linspace(0.0, 2 * numpy.pi, n_vertices, endpoint=False)
    return CellPolygon(id=cell_id,
                       timestamp=TIMESTAMP,
                       x=list(x_center + radius * numpy.cos(angles)),
                       y=list(y_center + radius * numpy.sin(angles)))


def main() -> None:
    rng = numpy.random.default_rng(seed=42)

    cells = [
        circular_cell("cell_with_vortex", VORTEX_X, VORTEX_Y, radius=8_000.0),
        circular_cell("cell_without_vortex", 10_000.0, 60_000.0, radius=8_000.0),
    ]

    meso_config = MesoConfig()

    meso_objects = detect_mesocyclones(synthetic_sweeps(RADAR_CONFIG, rng), cells, meso_config)

    logger.info("Detected %d meso object(s)", len(meso_objects))
    for meso_object in meso_objects:
        logger.info(
            "cell=%s rotation=%s radars=%s n_groups=%d x=%.0f y=%.0f depth=%.0f m rotational_velocity_mean=%.1f m/s",
            meso_object.cell_id, meso_object.rotation_type, meso_object.radars, meso_object.n_groups,
            meso_object.geometry.x, meso_object.geometry.y, meso_object.geometry.vertical_depth,
            meso_object.rotational_velocity_mean)

    print(meso_objects_to_json(meso_objects, meso_config.output_settings, indent=2))


if __name__ == "__main__":
    main()
