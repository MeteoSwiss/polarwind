"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause

Checks that the example scripts and configuration files in examples/ stay valid as the library evolves.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy
import pytest
import yaml

from polarwind.config.utils import load_meso_config, load_radar_config
from polarwind.data.rotation import RotationType

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
CONFIG_DIR = EXAMPLES_DIR / "config"


def _load_example(name: str) -> ModuleType:
    """Import an example script by file name (the examples directory is not a package)."""

    spec = importlib.util.spec_from_file_location(name, EXAMPLES_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(name="toy")
def fixture_toy() -> ModuleType:
    return _load_example("toy_detect_mesocyclones")


@pytest.fixture(name="real_data")
def fixture_real_data() -> ModuleType:
    return _load_example("real_data_detect_mesocyclones")


@pytest.fixture(name="sweep_dir")
def fixture_sweep_dir(tmp_path: Path, toy: ModuleType) -> Path:
    """Write the toy example's synthetic sweeps as one .npy file per radar and elevation."""

    for sweep in toy.synthetic_sweeps(toy.RADAR_CONFIG, numpy.random.default_rng(seed=42)):
        numpy.save(tmp_path / f"{sweep.radar.name}_{toy.TIMESTAMP:%Y%m%d%H%M}_{sweep.elevation.id:02d}.npy",
                   sweep.array)
    return tmp_path


def test_meteoswiss_radar_config_loads():
    """The MeteoSwiss network example is a valid radar configuration."""

    radar_config = load_radar_config(str(CONFIG_DIR / "radar_meteoswiss.yaml"))

    assert len(radar_config.radar_network) == 5
    assert len(radar_config.scan_strategy) == 20


def test_meso_config_uses_every_key():
    """Every setting in the meso example is a known setting, so none is silently ignored."""

    path = CONFIG_DIR / "meso.yaml"
    meso_config = load_meso_config(str(path))

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    assert meso_config.model_dump(exclude_unset=True) == raw


def test_toy_radar_config_matches_toy_script(toy: ModuleType):
    """The toy radar YAML describes the same configuration as the self-contained toy script."""

    radar_config = load_radar_config(str(CONFIG_DIR / "radar_toy.yaml"))

    assert radar_config == toy.RADAR_CONFIG


def test_real_data_example_detects_toy_mesocyclone(sweep_dir: Path, toy: ModuleType, real_data: ModuleType):
    """Reading the toy sweeps from files finds the toy example's single cyclonic mesocyclone."""

    cells = [toy.circular_cell("cell_with_vortex", toy.VORTEX_X, toy.VORTEX_Y, radius=8_000.0)]

    meso_objects = real_data.detect_from_files(sweep_dir, toy.TIMESTAMP, cells, CONFIG_DIR / "radar_toy.yaml",
                                               CONFIG_DIR / "meso.yaml")

    assert len(meso_objects) == 1
    assert meso_objects[0].rotation_type == RotationType.CYCLONIC
    assert sorted(meso_objects[0].radars) == ["A", "B"]


def test_real_data_example_reads_one_file_per_sweep(sweep_dir: Path, toy: ModuleType, real_data: ModuleType,
                                                    monkeypatch: pytest.MonkeyPatch):
    """The sweep generator reads a file only when the next sweep is requested."""

    loaded: list[Path] = []
    numpy_load = numpy.load

    def recording_load(path, *args, **kwargs):
        loaded.append(path)
        return numpy_load(path, *args, **kwargs)

    monkeypatch.setattr(numpy, "load", recording_load)

    sweeps = real_data.read_sweeps(sweep_dir, toy.TIMESTAMP, toy.RADAR_CONFIG)
    assert not loaded

    next(sweeps)
    assert len(loaded) == 1

    next(sweeps)
    assert len(loaded) == 2


def test_real_data_example_skips_missing_sweeps(sweep_dir: Path, toy: ModuleType, real_data: ModuleType):
    """A missing sweep file is skipped and the remaining sweeps are still read."""

    (sweep_dir / f"B_{toy.TIMESTAMP:%Y%m%d%H%M}_05.npy").unlink()

    sweeps = list(real_data.read_sweeps(sweep_dir, toy.TIMESTAMP, toy.RADAR_CONFIG))

    assert len(sweeps) == 9
    assert ("B", 5) not in {(sweep.radar.name, sweep.elevation.id) for sweep in sweeps}
