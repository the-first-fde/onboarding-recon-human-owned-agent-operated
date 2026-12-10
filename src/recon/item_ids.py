"""Canonical checklist identifier syntax and numeric ordering."""
import re

ITEM_ID_PATTERN = r"^ON-(0[1-9]|[1-9][0-9]{1,3})$"
ITEM_ID_EXTRACT = re.compile(r"(?<![^\W_])(?<!-)ON-(?:0[1-9]|[1-9][0-9]{1,3})(?![0-9])")


def is_item_id(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(ITEM_ID_PATTERN, value) is not None


def item_id_sort_key(value: str) -> int:
    if not is_item_id(value):
        raise ValueError("invalid item ID")
    return int(value[3:])
