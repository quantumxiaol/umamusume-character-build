"""Compare or import agent prompts and anime voice references into this build."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from umamusume_character_build.character_builder import _build_character_config, _load_character_map, _resolve_name_info, _slugify
from umamusume_character_build.voice_sources import name_key

SUPPORT_ROLES = {"hayakawa_tazuna", "kiryuin_aoi", "akikawa_yayoi"}
AUDIO = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def read_config(folder: Path) -> dict:
    path = folder / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def reference_files(folder: Path) -> dict[str, Path]:
    return {p.name: p for p in folder.glob("reference*")
            if p.is_file() and (p.suffix.lower() in AUDIO or p.suffix == ".txt")}


def prompt_inputs(root: Path) -> dict[str, Path]:
    inputs = {}
    for path in sorted(root.iterdir()):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            slug = _slugify(path.stem)
            if slug in inputs:
                raise ValueError(f"Ambiguous prompt inputs for {slug}")
            inputs[slug] = path
    return inputs


def crawler_prompt_files(root: Path) -> dict[str, Path]:
    """Return runtime prompts only, including NPCs absent from the voice index."""
    paths = {}
    for directory in sorted(root.iterdir()):
        source = directory / (directory.name + ".md")
        if directory.name.startswith((".", "_")) or not source.is_file():
            continue
        slug = _slugify(directory.name)
        if slug in paths:
            raise ValueError(f"Ambiguous crawler prompts for {slug}")
        paths[slug] = source
    return paths


def add_missing_prompts(crawler: Path, prompts: Path, apply: bool) -> None:
    if apply:
        prompts.mkdir(parents=True, exist_ok=True)
    existing = prompt_inputs(prompts) if prompts.is_dir() else {}
    count = 0
    for slug, src in crawler_prompt_files(crawler).items():
        if slug in existing:
            continue
        target = prompts / src.name
        data = src.read_bytes()
        if not data.decode("utf-8").strip():
            raise ValueError(f"Empty prompt: {src}")
        if apply:
            # Publish a complete file without replacing an input added since the scan.
            with tempfile.NamedTemporaryFile(dir=prompts) as staged:
                staged.write(data)
                staged.flush()
                shutil.copymode(src, staged.name)
                try:
                    os.link(staged.name, target)
                except FileExistsError:
                    continue
        print(target)
        count += 1
    print(f"{count} new crawler prompts")


def import_voice(voice: Path, card: Path, config: dict, desired: dict) -> dict:
    refs = reference_files(voice)
    if not refs:
        return config
    for name, path in refs.items():
        desired[card / name] = path.read_bytes()
    for name in ("instruct.txt", "sources.json", "asset_provenance.json"):
        if (voice / name).is_file():
            desired[card / name] = (voice / name).read_bytes()
    for obsolete in reference_files(card).keys() - refs.keys():
        desired[card / obsolete] = None

    anime_config = read_config(voice)
    config = config or anime_config.copy()
    settings = anime_config.get("voice_config")
    if settings:
        for key in ("ref_audio_path", "ref_text_path"):
            name = settings.get(key)
            if name and name not in refs:
                raise ValueError(f"Missing {key} in {voice}: {name}")
        config["voice_config"] = settings
    elif config.get("voice_config"):
        # Anime also has file-only roles. Bind the existing card to the actual clip.
        import soundfile as sf

        active, = [p for p in refs.values() if p.stem == "reference" and p.suffix.lower() in AUDIO]
        text = next(n for n in ("reference_jp.txt", "reference.txt") if n in refs)
        config["voice_config"] = dict(config["voice_config"], ref_audio_path=active.name,
                                      ref_text_path=text, sample_rate=sf.info(active).samplerate,
                                      no_voice="false")
    return config


def asset_changes(agent: Path, anime: Path, build: Path, prompts: Path, crawler: Path | None,
                  character_map: Path, prefer_crawler: bool = False) -> dict[Path, bytes | None]:
    inputs = prompt_inputs(prompts)
    records = _load_character_map(character_map)
    allowed = set(records) | {name_key(name) for name in SUPPORT_ROLES}
    changes: dict[Path, bytes | None] = {}
    crawler_prompts = crawler_prompt_files(crawler) if crawler else {}
    slugs = {p.name for root in (agent, anime) for p in root.iterdir()
             if p.is_dir() and name_key(p.name) in allowed}
    for slug in sorted(slugs | crawler_prompts.keys()):
        card = build / slug
        local = read_config(card)
        config = local.copy()
        desired = {}
        agent_prompt = agent / slug / "prompt.md"
        prompt = agent_prompt if agent_prompt.is_file() else crawler_prompts.get(slug)
        if prefer_crawler and slug in crawler_prompts:
            prompt = crawler_prompts[slug]
        if prompt:
            data = prompt.read_bytes()
            runtime = data.decode("utf-8").strip()
            if not runtime:
                raise ValueError(f"Empty prompt: {prompt}")
            filename = crawler_prompts[slug].name if slug in crawler_prompts else slug.title() + ".md"
            target = inputs.get(slug, prompts / filename)
            desired[target] = data
            # A prompt alone does not create a character card.
            if card.is_dir() or slug in slugs or slug in SUPPORT_ROLES:
                if not config:
                    config = read_config(agent / slug) or read_config(anime / slug)
                if "system_prompt" not in config:
                    info = _resolve_name_info(target.stem.replace("_", " "), records, runtime)
                    if slug == "kiryuin_aoi":
                        info["name_jp"] = "桐生院葵"
                    defaults = _build_character_config(card, runtime, info, None, None, None, None, no_voice=True)
                    config = defaults.model_dump(mode="json", exclude={"character_dir"}) | config
                config["system_prompt"] = runtime
                desired[card / "prompt.md"] = data

        if slug in slugs:
            config = import_voice(anime / slug, card, config, desired)
        if config != local:
            desired[card / "config.json"] = json.dumps(config, ensure_ascii=False, indent=2).encode()
        for target, data in desired.items():
            actual = target.read_bytes() if target.is_file() else None
            if actual != data:
                changes[target] = data
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=Path, default=Path("../umamusume-agent/characters"))
    parser.add_argument("--anime", type=Path, default=Path("../umamusume-anime/characters"))
    default_crawler = Path("../umamusume-web-crawler/results/roleplay_prompt")
    parser.add_argument("--crawler", type=Path, default=default_crawler if default_crawler.is_dir() else None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prefer-crawler", action="store_true", help="Use crawler prompts on conflicts with agent")
    mode.add_argument("--new-prompts-only", action="store_true", help="Add only missing crawler prompts to result-prompts")
    parser.add_argument("--character-map", type=Path, default=Path("umamusume_characters.json"))
    parser.add_argument("--apply", action="store_true", help="Back up differing local files, then update build")
    args = parser.parse_args()
    if args.new_prompts_only:
        if args.crawler is None:
            parser.error("--new-prompts-only requires a crawler prompt directory")
        add_missing_prompts(args.crawler, Path("result-prompts"), args.apply)
        return
    changes = asset_changes(args.agent, args.anime, Path("characters"), Path("result-prompts"),
                            args.crawler, args.character_map, args.prefer_crawler)
    for path in sorted(changes):
        print(path)
    print(f"{len(changes)} local files differ")
    if args.apply and changes:
        backups = Path("audio-reviews/backups")
        backups.mkdir(parents=True, exist_ok=True)
        backup = Path(tempfile.mkdtemp(dir=backups, prefix="sync-"))
        for path in changes:
            if path.exists():
                saved = backup / path
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, saved)
        print(f"Original files: {backup}")
        for path, data in changes.items():
            if data is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    tmp.write(data)
                staged = Path(tmp.name)
                mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
                staged.chmod(mode)
                staged.replace(path)


if __name__ == "__main__":
    main()
