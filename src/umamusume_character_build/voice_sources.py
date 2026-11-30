"""Resolve wiki English names and extracted ID-Japanese character directories.

Adapted from voice-clone-analysis's directory scanner. Deliberately use exact
identity matches instead of its substring fallback, to avoid mixing characters.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceChoice:
    path: Path
    audio_sha256: str
    text_sha256: str


def load_reference_choices(voice_dir: Path) -> dict[str, ReferenceChoice]:
    root = voice_dir.resolve()
    manifest = root.parent / f"{root.name}.selections.json"
    if not manifest.is_file():
        return {}
    choices = json.loads(manifest.read_text(encoding="utf-8"))
    return {
        slug: ReferenceChoice((root / row["path"]).resolve(), row["audio_sha256"], row["text_sha256"])
        for slug, row in choices.items()
    }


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
