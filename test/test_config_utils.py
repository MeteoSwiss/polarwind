"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import pytest
from pydantic import ValidationError

from polarwind.config.utils import _apply_resolution_defaults, load_meso_config, load_radar_config


def _elevation(elevation_id: int, resolution: dict | None = None) -> dict:
    data = {"id": elevation_id, "elevation_deg": 0.0, "nyquist": 10.0, "range_max": 100_000.0}
    if resolution is not None:
        data["resolution"] = resolution
    return data


def test_apply_resolution_defaults_fills_in_missing_elevation_resolution():
    """An elevation without its own resolution inherits the global polar_resolution."""

    data = {
        "polar_resolution": {
            "range": 500.0,
            "azimuth": 1.0
        },
        "scan_strategy": [_elevation(1)],
    }

    result = _apply_resolution_defaults(data)

    assert result["scan_strategy"][0]["resolution"] == {"range": 500.0, "azimuth": 1.0}


def test_apply_resolution_defaults_preserves_elevation_specific_resolution():
    """An elevation with its own resolution is left untouched, even if a global one is defined."""

    data = {
        "polar_resolution": {
            "range": 500.0,
            "azimuth": 1.0
        },
        "scan_strategy": [_elevation(1, resolution={
            "range": 250.0,
            "azimuth": 0.5
        })],
    }

    result = _apply_resolution_defaults(data)

    assert result["scan_strategy"][0]["resolution"] == {"range": 250.0, "azimuth": 0.5}


def test_apply_resolution_defaults_raises_when_resolution_missing_everywhere():
    """An elevation without a resolution and no global polar_resolution raises an error."""

    data = {"polar_resolution": None, "scan_strategy": [_elevation(1)]}

    with pytest.raises(ValueError, match="Missing resolution"):
        _apply_resolution_defaults(data)


def test_load_radar_config_applies_global_resolution(tmp_path):
    """A radar config YAML without per-elevation resolution is loaded using the global polar_resolution."""

    config_file = tmp_path / "radar.yaml"
    config_file.write_text("""
radar_network:
  - name: A
    x: 0.0
    y: 0.0
    height: 0.0

polar_resolution:
  range: 500.0
  azimuth: 1.0

scan_strategy:
  - id: 1
    elevation_deg: 0.0
    nyquist: 10.0
    range_max: 100000.0
""",
                           encoding="utf-8")

    radar_config = load_radar_config(str(config_file))

    assert radar_config.radar_network[0].name == "A"
    assert radar_config.scan_strategy[0].resolution.range == 500.0


def test_load_meso_config_builds_with_defaults(tmp_path):
    """A minimal meso config YAML is merged with all the model's default settings."""

    config_file = tmp_path / "meso.yaml"
    config_file.write_text("preproc_settings:\n  convolution_kernel_size_px: 5\n", encoding="utf-8")

    meso_config = load_meso_config(str(config_file))

    assert meso_config.preproc_settings.convolution_kernel_size_px == 5


@pytest.mark.parametrize(
    "yaml_text",
    [
        pytest.param("preproc_settings:\n  convolution_kernal_size_px: 5\n", id="misspelled_nested_setting"),
        pytest.param("shear_group_settings:\n  vorticity:\n    nearr: 0.02\n", id="misspelled_deeply_nested_setting"),
        pytest.param("output_settings:\n  include_shear_group: true\n", id="misspelled_output_setting"),
        pytest.param("unknown_settings:\n  value: 1\n", id="unknown_top_level_section"),
    ],
)
def test_load_meso_config_rejects_unknown_settings(tmp_path, yaml_text: str):
    """An unknown or misspelled setting raises an error naming the key instead of being silently ignored."""

    config_file = tmp_path / "meso.yaml"
    config_file.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_meso_config(str(config_file))
