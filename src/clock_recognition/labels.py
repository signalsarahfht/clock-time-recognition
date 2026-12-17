"""Strict 12-hour label conversion shared by preparation and training."""

import hashlib
import re
import unicodedata
from pathlib import PureWindowsPath


def storage_name(name):
    """Return the local filename only. Never replace the original CSV image_id."""
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"Not an image basename: {name!r}")
    path = PureWindowsPath(name)
    if re.search(r'[<>:"|?*\x00-\x1f]', name) or name.endswith((" ", ".")) or path.is_reserved():
        suffix = path.suffix if re.fullmatch(r"\.[a-zA-Z0-9]+", path.suffix) else ".img"
        return "encoded_" + hashlib.sha256(name.encode("utf-8")).hexdigest() + suffix
    return name


def _text(value):
    return "" if value is None else unicodedata.normalize("NFKC", str(value)).strip()


def parse_time(hour=None, minute=None, time_string=None):
    """Return (1..12, 0..59). Reject inconsistent or partially invalid fields."""
    parts = [_text(hour), _text(minute)]
    if not any(parts):
        parts[0] = _text(time_string)
    values = [None, None]
    for index, text in enumerate(parts):
        if not text:
            continue
        pair = re.fullmatch(
            r"([0-9]{1,2})\s*(?::|点|时)\s*([0-9]{1,2})\s*分?(?:\s*(?:AM|PM|None))?",
            text, flags=re.I,
        )
        if pair:
            updates = enumerate(map(int, pair.groups()))
        else:
            match = re.fullmatch(r"([0-9]{1,2})\s*" + (r"[点时]?" if index == 0 else r"分?"), text)
            if not match:
                raise ValueError(f"invalid field {text!r}")
            updates = [(index, int(match[1]))]
        for pos, value in updates:
            if pos == 0:
                if not 0 <= value <= 23:
                    raise ValueError(f"hour outside 0..23: {value}")
                value = value % 12 or 12
            if values[pos] not in (None, value):
                raise ValueError(f"inconsistent time fields {parts!r}")
            values[pos] = value
    h, m = values
    if h not in range(1, 13) or m not in range(60):
        raise ValueError(f"missing or out of range: {parts!r}")
    return h, m
