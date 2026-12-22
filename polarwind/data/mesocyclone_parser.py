"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

import json
from pathlib import Path

import pandas


def meso_objects_from_json(source: str | Path, include_shear_groups: bool = False) -> pandas.DataFrame:
    """Parse a meso-objects JSON file (or JSON string) into a flat DataFrame.

    If ``include_shear_groups`` is True, each row corresponds to one shear group, with the
    parent meso-object and shear-group fields flattened and prefixed with ``meso_`` and
    ``shear_group_`` respectively. If False, the ``shear_groups`` field is dropped and each
    row corresponds to one meso object.

    :raises ValueError: If ``include_shear_groups`` is True but the JSON was written without
        shear groups (``MesoOutputSettings.include_shear_groups`` disabled).
    """
    path = Path(source)
    raw = path.read_text(encoding="utf-8") if path.is_file() else str(source)
    meso_objects = json.loads(raw)

    if not include_shear_groups:
        records = [{
            f"meso_{key}": value
            for key, value in meso_object.items() if key != "shear_groups"
        } for meso_object in meso_objects]
        return pandas.json_normalize(records, sep="_")

    if any("shear_groups" not in meso_object for meso_object in meso_objects):
        raise ValueError("The meso objects were written without shear groups; "
                         "parse them with include_shear_groups=False.")

    records = []
    for meso_object in meso_objects:
        meso_fields = {f"meso_{key}": value for key, value in meso_object.items() if key != "shear_groups"}

        for shear_group in meso_object["shear_groups"]:
            record = dict(meso_fields)
            record.update({f"shear_group_{key}": value for key, value in shear_group.items()})
            records.append(record)

    return pandas.json_normalize(records, sep="_")
