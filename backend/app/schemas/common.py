from typing import Annotated, Optional

from pydantic import BeforeValidator, StringConstraints


def _blank_to_none(value):
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _strip(value):
    if isinstance(value, str):
        return value.strip()
    return value


RequiredName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
OptionalPhone = Annotated[
    Optional[Annotated[str, StringConstraints(strip_whitespace=True, max_length=20)]],
    BeforeValidator(_blank_to_none),
]
OptionalText40 = Annotated[
    Optional[Annotated[str, StringConstraints(strip_whitespace=True, max_length=40)]],
    BeforeValidator(_blank_to_none),
]
OptionalNote = Annotated[
    Optional[Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]],
    BeforeValidator(_blank_to_none),
]
