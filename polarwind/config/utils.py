"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import copy

import yaml

from polarwind.config.radar import RadarConfig
from polarwind.config.meso import MesoConfig


def _apply_resolution_defaults(data: dict) -> dict:
    """Apply the global polar resolution to elevations that lack one.

    Args:
        data: Configuration dictionary containing the optional global
            ``polar_resolution`` and the ``scan_strategy`` list.

    Returns:
        Configuration dictionary with missing elevation resolutions filled
        from the global resolution.

    Raises:
        ValueError: If an elevation has no resolution and no global
            ``polar_resolution`` is defined.
    """
    global_res = data.get("polar_resolution")

    for elevation in data.get("scan_strategy", []):
        if "resolution" not in elevation:
            if global_res is None:
                raise ValueError(
                    "Missing resolution: neither elevation nor polar_resolution defined"
                )

            elevation["resolution"] = copy.deepcopy(global_res)

    return data


def load_radar_config(path: str) -> RadarConfig:
    """Load and validate a radar configuration from a YAML file.

    Missing elevation resolutions are inherited from the global
    ``polar_resolution`` when available.

    Args:
        path: Path to the YAML radar configuration file.

    Returns:
        Validated radar configuration.

    Raises:
        ValueError: If a required resolution is missing or the configuration
            fails Pydantic validation.
        OSError: If the file cannot be opened.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data = _apply_resolution_defaults(data)

    return RadarConfig.model_validate(data)


def load_meso_config(path: str) -> MesoConfig:
    """Load and validate mesocyclone settings from a YAML file.

    Args:
        path: Path to the YAML mesocyclone configuration file.

    Returns:
        Validated mesocyclone configuration.

    Raises:
        ValueError: If the configuration fails Pydantic validation.
        OSError: If the file cannot be opened.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data = _apply_resolution_defaults(data)

    return MesoConfig.model_validate(data)
