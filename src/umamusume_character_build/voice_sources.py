"""Resolve wiki English names and extracted ID-Japanese character directories.

Adapted from voice-clone-analysis's directory scanner. Deliberately use exact
identity matches instead of its substring fallback, to avoid mixing characters.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path


def name_key(value: str) -> str:
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff]+", "",
                  unicodedata.normalize("NFKC", value).casefold())


def character_voice_dirs(root: Path, *, names: list[str], character_id: str | None = None) -> list[Path]:
    if not root.is_dir():
        return []
    keys = {name_key(name) for name in names if name}
    matches = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        match = re.fullmatch(r"(\d+)[-_](.+)", child.name)
        if match and character_id:
            matched = match[1] == character_id
        else:
            matched = name_key(match[2] if match else child.name) in keys
        if matched:
            matches.append(child)
    return matches
