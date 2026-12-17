"""
Copyright (c) 2026 MeteoSwiss, contributors listed in AUTHORS

Distributed under the terms of the BSD 3-Clause License.

SPDX-License-Identifier: BSD-3-Clause
"""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base class for configuration models that reject unknown fields.

    A misspelled or renamed setting raises a validation error naming the offending key,
    instead of being silently ignored and replaced by its default value.
    """

    model_config = ConfigDict(extra="forbid")
