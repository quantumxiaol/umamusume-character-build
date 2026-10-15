"""Content-addressed local analysis cache; entries never contain pickle data."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_key(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def analysis_versions() -> dict[str, str]:
    result = {}
    for package in ("numpy", "soundfile", "librosa", "torch", "torchaudio", "silero-vad", "transformers"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "unavailable"
    return result


def read_cache(root: Path | None, namespace: str, key: str):
    if root is None:
        return None
    try:
        return json.loads((root / namespace / f"{key}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_cache(root: Path | None, namespace: str, key: str, value: object) -> None:
    if root is None:
        return
    directory = root / namespace
    directory.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as out:
            temp = Path(out.name)
            json.dump(value, out, ensure_ascii=False, allow_nan=False)
        os.replace(temp, directory / f"{key}.json")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
