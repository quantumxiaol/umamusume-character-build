"""Rebuild result-voices from the two DPKG exports, keeping the previous library."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from umamusume_character_build.voice_sources import name_key


def character_folders(root: Path) -> dict[str, Path]:
    folders = {}
    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            key = name_key(folder.name)
            if key in folders:
                raise ValueError(f"Ambiguous English folder: {folder}")
            folders[key] = folder
    return folders


def translations(folder: Path) -> dict[str, Path]:
    """Retain an existing translation only for unambiguous, identical Japanese text."""
    matches = defaultdict(dict)
    for zh in folder.glob("*_zh.txt"):
        stem = zh.name.removesuffix("_zh.txt")
        for suffix in ("_jp.txt", "_ja.txt", ".txt"):
            jp = folder / (stem + suffix)
            if jp.is_file():
                text = zh.read_text(encoding="utf-8-sig").strip()
                if text:
                    matches[jp.read_text(encoding="utf-8-sig").strip()][text] = zh
                break
    return {jp: next(iter(options.values())) for jp, options in matches.items() if len(options) == 1}


def populate(source: Path, index: Path, previous: Path, staging: Path) -> tuple[int, int, int]:
    rows = json.loads(index.read_text(encoding="utf-8"))["characters"]
    by_id = {str(row["id"]): row for row in rows if row.get("id")}
    existing = character_folders(previous) if previous.is_dir() else {}
    batches = defaultdict(list)
    owners = {}
    for export in ("dpkg-voices", "dpkg-character-voice"):
        folders = [p for p in sorted((source / export).iterdir()) if p.is_dir()]
        if not folders:
            raise ValueError(f"Empty export: {source / export}")
        for folder in folders:
            ident, _, japanese = folder.name.partition("-")
            row = by_id.get(ident)
            if not row or unicodedata.normalize("NFKC", japanese) != unicodedata.normalize("NFKC", row["name_ja"]):
                raise ValueError(f"ID/Japanese name mismatch: {folder}")
            name = row["name_en"]
            key = name_key(name)
            if not key or Path(name).name != name or owners.setdefault(key, ident) != ident:
                raise ValueError(f"Invalid or ambiguous English name: {name}")
            batches[existing[key].name if key in existing else name].append(folder)

    clips = translated = 0
    for name, sources in batches.items():
        dest = staging / name
        dest.mkdir()
        zh_by_jp = translations(previous / name)
        for folder in sources:
            waves = sorted(folder.rglob("*.wav"))
            if not waves:
                raise ValueError(f"Empty character folder: {folder}")
            for wav in waves:
                jp = wav.with_suffix(".txt")
                text = jp.read_text(encoding="utf-8-sig").strip()
                if not text or (dest / wav.name).exists():
                    raise ValueError(f"Missing dialogue or filename collision: {wav}")
                shutil.copyfile(wav, dest / wav.name)
                shutil.copyfile(jp, dest / f"{wav.stem}_jp.txt")
                if text in zh_by_jp:
                    shutil.copyfile(zh_by_jp[text], dest / f"{wav.stem}_zh.txt")
                    translated += 1
                clips += 1
    return len(batches), clips, translated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results-dpkg"))
    parser.add_argument("--index", type=Path, default=Path("../umamusume-web-crawler/umamusume_characters.json"))
    parser.add_argument("--output", type=Path, default=Path("result-voices"))
    args = parser.parse_args()
    output = args.output.resolve()
    source = args.source.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("source and output must be separate directories")
    with tempfile.TemporaryDirectory(prefix=".dpkg-import-", dir=output.parent) as temporary:
        staged = Path(temporary) / "voices"
        staged.mkdir()
        counts = populate(source, args.index, output, staged)
        backup = None
        if output.exists():
            backups = output.parent / "audio-reviews" / "backups"
            backups.mkdir(parents=True, exist_ok=True)
            backup = Path(tempfile.mkdtemp(prefix="dpkg-", dir=backups)) / output.name
            output.rename(backup)
        try:
            staged.rename(output)
        except OSError:
            if backup:
                backup.rename(output)
            raise
    print(f"Imported {counts[0]} characters, {counts[1]} WAV/JP pairs, {counts[2]} matching ZH translations")
    if backup:
        print(f"Previous library: {backup}")


if __name__ == "__main__":
    main()
