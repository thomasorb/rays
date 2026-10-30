from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass
class ConfigField:

    name: str

    value: object

    type: str


def discover_config_fields():

    fields = []

    for name, value in (
        config._DEFAULTS.items()
    ):

        if isinstance(
            value,
            bool,
        ):

            field_type = "bool"

        elif isinstance(
            value,
            int,
        ):

            field_type = "int"

        elif isinstance(
            value,
            float,
        ):

            field_type = "float"

        elif isinstance(
            value,
            str,
        ):

            field_type = "str"

        else:

            continue

        fields.append(

            ConfigField(

                name=name,

                value=value,

                type=field_type,
            )
        )

    return sorted(
        fields,
        key=lambda field: field.name,
    )
