"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause

Checks that the example configuration files in examples/config stay valid as the library evolves.
"""

import importlib.util
from pathlib import Path

import yaml

from polarwind.config.utils import load_meso_config, load_radar_config

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
CONFIG_DIR = EXAMPLES_DIR / "config"


def _load_toy_script():
    spec = importlib.util.spec_from_file_location("toy_detect_mesocyclones",
                                                  EXAMPLES_DIR / "toy_detect_mesocyclones.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_toy_radar_config_matches_toy_script():
    """The toy radar YAML describes the same configuration as the self-contained toy script."""

    radar_config = load_radar_config(str(CONFIG_DIR / "radar_toy.yaml"))

    assert radar_config == _load_toy_script().RADAR_CONFIG
