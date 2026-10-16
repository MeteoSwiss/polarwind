import copy
import yaml

from polarwind.config.radar import RadarConfig
from polarwind.config.meso import MesoConfig


def _apply_resolution_defaults(data: dict) -> dict:
    global_res = data.get("polar_resolution")

    for elevation in data.get("scan_strategy", []):
        if "resolution" not in elevation:
            if global_res is None:
                raise ValueError("Missing resolution: neither elevation nor polar_resolution defined")

            elevation["resolution"] = copy.deepcopy(global_res)

    return data


def load_radar_config(path: str) -> RadarConfig:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data = _apply_resolution_defaults(data)

    return RadarConfig.model_validate(data)


def load_meso_config(path: str) -> MesoConfig:

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data = _apply_resolution_defaults(data)

    return MesoConfig.model_validate(data)
