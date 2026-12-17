"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause

Template: run the mesocyclone detection on real data, reading one sweep file at a time.

detect_mesocyclones processes the sweeps one at a time, keeping only the shear groups found in each.
read_sweeps is a generator that reads one file per yield, so only one sweep is held in memory at any
time, however many radars and elevations the network has.

The files are assumed to hold one dealiased radial velocity sweep each, as an (azimuth, range) array
in NumPy's .npy format, named <radar>_<YYYYmmddHHMM>_<elevation id>.npy. Replace the file name pattern
and numpy.load with whatever matches your data.
"""

from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

import numpy

from polarwind.config.cell import CellPolygon
from polarwind.config.radar import RadarConfig
from polarwind.config.utils import load_meso_config, load_radar_config
from polarwind.data.mesocyclone import MesoObject
from polarwind.data.sweep import SweepDataInput
from polarwind.meso.mesocyclone import detect_mesocyclones


def read_sweeps(data_dir: Path, timestamp: datetime, radar_config: RadarConfig) -> Iterator[SweepDataInput]:
    """Yield the dealiased velocity sweeps of one timestamp, reading one file at a time."""

    for radar in radar_config.radar_network:
        for elevation in radar_config.scan_strategy:
            path = data_dir / f"{radar.name}_{timestamp:%Y%m%d%H%M}_{elevation.id:02d}.npy"
            if not path.exists():
                continue  # a missing sweep is skipped; the others are still used
            yield SweepDataInput(prod_name="DV",
                                 timestamp=timestamp,
                                 radar=radar,
                                 elevation=elevation,
                                 array=numpy.load(path))


def detect_from_files(data_dir: Path, timestamp: datetime, cells: Iterable[CellPolygon], radar_config_path: Path,
                      meso_config_path: Path) -> list[MesoObject]:
    """Detect the mesocyclones of one timestamp from sweep files and YAML configuration files.

    The cells are the thunderstorm cells at this timestamp, e.g. from a cell-tracking product.
    """

    radar_config = load_radar_config(str(radar_config_path))
    meso_config = load_meso_config(str(meso_config_path))

    # A new generator is needed for every call: it can only be consumed once.
    return detect_mesocyclones(read_sweeps(data_dir, timestamp, radar_config), cells, meso_config)
