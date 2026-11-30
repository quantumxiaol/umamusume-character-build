"""
Character Builder - local build using prompt/voice results.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .model import CharacterConfig, Metadata, Personality, VoiceConfig
from .quality_filter import AudioQuality
from .audio_selection import AudioSelection, _select_best_audio, export_reference
from .audio_ranking import RankingOptions
from .voice_sources import character_voice_dirs, load_reference_choices

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CharacterNameRecord:
    name_zh: str
    name_en: str
    name_jp: Optional[str] = None
    wiki_title: Optional[str] = None
    character_id: Optional[str] = None


def _normalize_name(value: str) -> str:
    cleaned = value.strip().replace("_", " ").replace("\u3000", " ")
    cleaned = " ".join(cleaned.split())
    return cleaned.lower()


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[\\/]+", " ", value)
    cleaned = re.sub(r"[^0-9A-Za-z\u3040-\u30ff\u3400-\u9fff._ -]+", " ", cleaned)
    slug = _normalize_name(cleaned).replace(" ", "_").strip("._")
    return slug or "unknown"


def _hyphenated_filename_name(value: str) -> str:
    cleaned = value.strip().replace("_", " ").replace("\u3000", " ")
    cleaned = " ".join(cleaned.split())
    return re.sub(r"[^A-Za-z0-9]+", "-", cleaned).strip("-") or "unknown"


def _character_lookup_key(value: str) -> str:
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff]+", "", value.casefold())


def _load_character_map(
    path: Path,
    overrides_path: Optional[Path] = None,
) -> Dict[str, CharacterNameRecord]:
    records: Dict[str, CharacterNameRecord] = {}

    if not path.exists():
        logger.warning("Character map not found: %s", path)
    else:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        raw_records: List[Dict[str, object]]
        if isinstance(data, dict) and isinstance(data.get("characters"), list):
            raw_records = [item for item in data["characters"] if isinstance(item, dict)]
        elif isinstance(data, dict):
            raw_records = [
                {"name_cn": name_zh, "name_en": name_en}
                for name_zh, name_en in data.items()
                if isinstance(name_zh, str) and isinstance(name_en, str)
            ]
        else:
            raise ValueError("character map must be a cn-to-en mapping or a schema-v2 index")

        for item in raw_records:
            name_zh = str(item.get("name_cn") or item.get("name_zh") or "").strip()
            name_en = str(item.get("name_en") or "").strip()
            if not name_zh or not name_en:
                continue
            name_jp = str(item.get("name_ja") or item.get("name_jp") or "").strip() or None
            wiki_title = str(item.get("wiki_title") or "").strip() or None
            records[_character_lookup_key(name_en)] = CharacterNameRecord(
                name_zh=name_zh,
                name_en=name_en,
                name_jp=name_jp,
                wiki_title=wiki_title,
                character_id=str(item["id"]) if item.get("id") is not None else None,
            )

    if overrides_path and overrides_path.exists():
        with overrides_path.open("r", encoding="utf-8") as handle:
            overrides = json.load(handle)
        if not isinstance(overrides, dict):
            raise ValueError("character name overrides must be an object mapping cn to en")

        for name_zh, name_en in overrides.items():
            if not isinstance(name_zh, str) or not isinstance(name_en, str):
                continue
            name_zh = name_zh.strip()
            name_en = name_en.strip()
            if not name_zh or not name_en:
                continue
            key = _character_lookup_key(name_en)
            existing = records.get(key)
            records[key] = CharacterNameRecord(
                name_zh=name_zh,
                name_en=name_en,
                name_jp=existing.name_jp if existing else None,
                wiki_title=existing.wiki_title if existing else None,
                character_id=existing.character_id if existing else None,
            )

    return records


def _load_prompt(prompt_path: Path) -> str:
    return prompt_path.read_text(encoding="utf-8").strip()


def _copy_prompt(prompt_path: Path, character_dir: Path) -> Path:
    target = character_dir / "prompt.md"
    shutil.copy2(prompt_path, target)
    return target


def _copy_audio(selection: AudioSelection, character_dir: Path) -> Tuple[Path, Optional[Path], Optional[Path]]:
    # Stage first: a manually selected input may be the existing reference itself.
    with tempfile.TemporaryDirectory(prefix=".reference-", dir=character_dir.parent) as staging:
        staged = export_reference(selection, Path(staging))
        _cleanup_reference_assets(character_dir)
        targets = []
        for path in staged:
            target = character_dir / path.name if path else None
            if path:
                shutil.move(str(path), target)
            targets.append(target)
    return tuple(targets)


def _build_character_config(
    character_dir: Path,
    prompt_text: str,
    name_info: Dict[str, str],
    audio_target: Optional[Path],
    text_jp_target: Optional[Path],
    text_zh_target: Optional[Path],
    quality: Optional[AudioQuality],
    no_voice: bool = False,
    tts_model: str = "IndexTTS2",
) -> CharacterConfig:
    ref_text_path = None
    if text_jp_target:
        ref_text_path = text_jp_target.name
    elif text_zh_target:
        ref_text_path = text_zh_target.name

    sample_rate = quality.sample_rate if quality and quality.sample_rate else 22050
    ref_audio_path = audio_target.name if audio_target else None

    return CharacterConfig(
        id=f"uma_{_slugify(name_info['name_en'])}",
        name_zh=name_info.get("name_zh") or name_info["name_en"],
        name_en=name_info["name_en"],
        name_jp=name_info.get("name_jp") or name_info["name_en"],
        version="1.0",
        created_at=datetime.now(),
        last_updated=datetime.now(),
        system_prompt=prompt_text,
        personality=Personality(),
        voice_config=VoiceConfig(
            model=tts_model,
            ref_audio_path=ref_audio_path,
            ref_text_path=ref_text_path,
            no_voice="true" if no_voice else "false",
            language_code="ja-JP",
            sample_rate=sample_rate,
        ),
        metadata=Metadata(
            cv=name_info.get("cv"),
            birthday=name_info.get("birthday"),
            height=name_info.get("height"),
            source_wiki=name_info.get("source_wiki"),
            retrieved_at=datetime.now(),
        ),
        character_dir=character_dir,
    )


def _cleanup_reference_assets(character_dir: Path) -> None:
    for filename in (
        "reference.mp3",
        "reference.wav",
        "reference.flac",
        "reference.m4a",
        "reference.ogg",
        "reference_jp.txt",
        "reference_zh.txt",
    ):
        path = character_dir / filename
        if path.exists() and path.is_file():
            path.unlink()


def _save_character_config(character: CharacterConfig) -> None:
    config_path = character.character_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(
            character.model_dump(mode="json", exclude={"character_dir"}),
            handle,
            ensure_ascii=False,
            indent=2,
        )


def _iter_image_dirs(image_dir: Path) -> Dict[str, Path]:
    aliases = {
        "result-images": "results-images",
        "results-images": "result-images",
    }
    if not image_dir.exists() and image_dir.name in aliases:
        fallback = image_dir.with_name(aliases[image_dir.name])
        if fallback.exists():
            logger.warning("Image directory %s not found, using %s instead.", image_dir, fallback)
            image_dir = fallback

    if not image_dir.exists():
        logger.warning("Image directory not found: %s. Character images will be skipped.", image_dir)
        return {}
    return {_normalize_name(p.name): p for p in image_dir.iterdir() if p.is_dir()}


def _select_character_image(source_dir: Path, prefix: str) -> Optional[Path]:
    allowed_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
    prefix_lower = prefix.lower()
    candidates = [
        path
        for path in source_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in allowed_suffixes
        and path.name.lower().startswith(f"{prefix_lower}_")
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: (path.stat().st_size, path.name), reverse=True)[0]


def _select_character_image_variants(source_dir: Path, prefix: str) -> List[Tuple[int, Path]]:
    allowed_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
    prefix_lower = prefix.lower()
    candidates = [
        path
        for path in source_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in allowed_suffixes
        and path.name.lower().startswith(f"{prefix_lower}_")
    ]

    selected: Dict[int, Path] = {}
    unnumbered: List[Path] = []
    for path in candidates:
        # Upstream names end in a two-digit costume/image variant, for example
        # Jsf_103301.png -> 01 and Jsf_103302.png -> 02.
        match = re.search(r"(\d{2})$", path.stem)
        variant = int(match.group(1)) if match else 0
        if variant <= 0:
            unnumbered.append(path)
            continue

        current = selected.get(variant)
        if current is None or (path.stat().st_size, path.name) > (current.stat().st_size, current.name):
            selected[variant] = path

    # Keep accepting non-standard Jsf_* names. They fill the first unused slots
    # without displacing explicit 01/02/03 variants.
    for path in sorted(unnumbered, key=lambda item: (item.stat().st_size, item.name), reverse=True):
        variant = 1
        while variant in selected:
            variant += 1
        selected[variant] = path

    return sorted(selected.items())


def _cleanup_packaged_images(
    character_dir: Path,
    target_prefix: str,
    filename_name: str,
    dry_run: bool = False,
) -> None:
    if not character_dir.exists():
        return

    generated_name = re.compile(
        rf"{re.escape(target_prefix)}(?:_\d+)?_{re.escape(filename_name)}\.(?:png|jpe?g|webp)",
        re.IGNORECASE,
    )
    for path in character_dir.iterdir():
        if not path.is_file() or not generated_name.fullmatch(path.name):
            continue
        if dry_run:
            logger.info('Would remove old packaged image "%s"', path)
        else:
            path.unlink()


def package_character_images(
    name_en: str,
    character_dir: Path,
    image_dirs: Dict[str, Path],
    dry_run: bool = False,
) -> List[Path]:
    source_dir = image_dirs.get(_normalize_name(name_en))
    if not source_dir:
        logger.warning("Skip images for %s: image directory not found", name_en)
        return []

    filename_name = _hyphenated_filename_name(name_en)
    copied: List[Path] = []

    jsf_variants = _select_character_image_variants(source_dir, "Jsf")
    if not jsf_variants:
        logger.warning("Skip JSF image for %s: no Jsf_* file in %s", name_en, source_dir)
    else:
        _cleanup_packaged_images(character_dir, "JSF", filename_name, dry_run=dry_run)
        for variant, source in jsf_variants:
            variant_suffix = "" if variant == 1 else f"_{variant}"
            target = character_dir / f"JSF{variant_suffix}_{filename_name}{source.suffix.lower()}"
            if dry_run:
                logger.info('Would copy "%s" -> "%s"', source, target)
            else:
                character_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                logger.info('Copied "%s" -> "%s"', source, target)
            copied.append(target)

    zf_source = _select_character_image(source_dir, "Zf")
    if not zf_source:
        logger.warning("Skip ZF image for %s: no Zf_* file in %s", name_en, source_dir)
    else:
        _cleanup_packaged_images(character_dir, "ZF", filename_name, dry_run=dry_run)
        target = character_dir / f"ZF_{filename_name}{zf_source.suffix.lower()}"
        if dry_run:
            logger.info('Would copy "%s" -> "%s"', zf_source, target)
        else:
            character_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(zf_source, target)
            logger.info('Copied "%s" -> "%s"', zf_source, target)
        copied.append(target)
    return copied


def _split_prompt_name_aliases(value: str) -> Tuple[Optional[str], Optional[str]]:
    aliases = [part.strip() for part in re.split(r"[/／|｜]", value) if part.strip()]
    if not aliases:
        return None, None

    english = None
    japanese = None
    for alias in aliases:
        if english is None and re.search(r"[A-Za-z]", alias):
            english = alias
        if japanese is None and re.search(r"[\u3040-\u30ff]", alias):
            japanese = alias

    return english or aliases[0], japanese


def _extract_names_from_prompt(prompt_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    # Match title patterns like: # 角色扮演提示词：爱慕织姬（Admire Vega）
    patterns = [
        re.compile(r"角色扮演提示词[:：]\s*([^\(\n（]+?)\s*[（(]\s*([^\)）\n]+?)\s*[)）]"),
        re.compile(r"角色提示词[:：]\s*([^\(\n（]+?)\s*[（(]\s*([^\)）\n]+?)\s*[)）]"),
    ]
    for line in prompt_text.splitlines()[:24]:
        candidate = line.strip().lstrip("#").strip()
        if not candidate:
            continue
        for pattern in patterns:
            match = pattern.search(candidate)
            if match:
                name_zh = match.group(1).strip().strip("*")
                name_en, name_jp = _split_prompt_name_aliases(match.group(2).strip().strip("*"))
                if name_zh or name_en or name_jp:
                    return name_zh or None, name_en or None, name_jp or None
    return None, None, None


def _japanese_name_from_profile(prompt_text: str, name_zh: str) -> Optional[str]:
    # Crawler profiles give the written name before any pronunciation in parentheses.
    if not name_zh:
        return None
    pattern = re.compile(
        r"^(?:-\s*姓名(?:与(?:身份|职衔|所属))?[:：]\s*|扮演主体是[^（）()]*?)"
        + re.escape(name_zh)
        + r"\s*[（(]([ぁ-ヿ㐀-鿿々〆]+)(?:[/／][^（）()\n]+)?[）)]"
    )
    for line in prompt_text.splitlines()[:24]:
        match = pattern.match(line.strip().replace("**", ""))
        if match:
            japanese = match.group(1)
            same_name_ends = japanese[0] == name_zh[0] and japanese[-1] == name_zh[-1]
            if re.search(r"[ぁ-ヿ]", japanese) or same_name_ends:
                return japanese
    return None


def _resolve_name_info(
    prompt_en: str,
    character_names: Dict[str, CharacterNameRecord],
    prompt_text: str,
) -> Dict[str, str]:
    normalized = _normalize_name(prompt_en)
    prompt_name_zh, prompt_name_en, prompt_name_jp = _extract_names_from_prompt(prompt_text)
    name_record = character_names.get(_character_lookup_key(prompt_en))
    name_zh = (name_record.name_zh if name_record else None) or prompt_name_zh or prompt_en
    name_en = prompt_en
    if prompt_name_en and _normalize_name(prompt_name_en) == normalized:
        name_en = prompt_name_en
    name_jp = (
        (name_record.name_jp if name_record else None)
        or prompt_name_jp
        or _japanese_name_from_profile(prompt_text, prompt_name_zh or name_zh)
        or name_en
    )
    wiki_title = (name_record.wiki_title if name_record else None) or name_zh
    return {
        "name_en": name_en,
        "name_zh": name_zh,
        "name_jp": name_jp,
        "source_wiki": f"https://wiki.biligame.com/umamusume/{wiki_title}",
    }


def build_characters(
    prompt_dir: Path,
    voice_dir: Path,
    image_dir: Path,
    output_dir: Path,
    character_map_path: Path,
    workers: int = 1,
    dry_run: bool = False,
    target_characters: Optional[Iterable[str]] = None,
    max_candidates: Optional[int] = None,
    include_images: bool = False,
    character_name_overrides_path: Optional[Path] = None,
    audio_review_dir: Optional[Path] = None,
    reference_audio: Optional[Path] = None,
    tts_model: str = "IndexTTS2",
    ranking_options: Optional[RankingOptions] = None,
    extra_voice_dirs: tuple[Path, ...] = (),
) -> List[str]:
    for root in extra_voice_dirs:
        if not root.is_dir():
            raise FileNotFoundError(f"Extra voice root is unavailable: {root}")
    options = ranking_options or RankingOptions(cache_dir=Path(".cache/audio-selection"))
    if dry_run:
        # No cache/report/model-directory writes in preview mode.
        options = replace(options, cache_dir=None)
    prompt_files = sorted([p for p in prompt_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}])
    if voice_dir.exists():
        voice_dirs = { _normalize_name(p.name): p for p in voice_dir.iterdir() if p.is_dir() }
    else:
        logger.warning(
            "Primary voice directory not found: %s; checking additional roots and explicit reference.",
            voice_dir,
        )
        voice_dirs = {}

    image_dirs = _iter_image_dirs(image_dir) if include_images else {}
    character_names = _load_character_map(character_map_path, character_name_overrides_path)
    reference_choices = load_reference_choices(voice_dir)
    target_set: Optional[Set[str]] = None
    if target_characters:
        target_set = {_normalize_name(name) for name in target_characters if name and name.strip()}

    if reference_audio and (not target_set or len(target_set) != 1):
        raise ValueError("reference_audio requires exactly one target character")

    built: List[str] = []

    for prompt_path in prompt_files:
        prompt_en = prompt_path.stem.replace("_", " ").strip()
        normalized = _normalize_name(prompt_en)
        if target_set and normalized not in target_set:
            continue
        voice_path = voice_dirs.get(normalized)

        prompt_text = _load_prompt(prompt_path)
        if not prompt_text:
            logger.warning("Skip %s: prompt file is empty", prompt_en)
            continue

        name_info = _resolve_name_info(prompt_en, character_names, prompt_text)
        record = character_names.get(_character_lookup_key(prompt_en))
        voice_matches = []
        for root in (voice_dir, *extra_voice_dirs):
            voice_matches.extend(character_voice_dirs(
                root, names=[prompt_en, name_info["name_en"], name_info["name_jp"], name_info["name_zh"]],
                character_id=record.character_id if record else None))
        if voice_matches:
            voice_path = voice_matches[0]
        character_slug = _slugify(name_info["name_en"])
        character_dir = output_dir / character_slug

        selection: Optional[AudioSelection] = None
        no_voice = False
        if not voice_path and not reference_audio:
            logger.warning("Build %s without voice: voice directory not found", prompt_en)
        selection = _select_best_audio(
            voice_path or (reference_audio.parent if reference_audio else voice_dir / prompt_en),
            workers=workers, max_candidates=max_candidates,
            report_path=None if dry_run else character_dir / "audio_selection.json",
            review_dir=audio_review_dir / character_slug if audio_review_dir and not dry_run else None,
            reference_audio=reference_audio,
            ranking_options=options,
            extra_voice_dirs=tuple(voice_matches[1:]),
            choice=reference_choices.get(character_slug),
        )
        if not selection:
            no_voice = True
            logger.warning("Build %s without voice: no valid audio after filtering in %s", prompt_en, voice_path)

        logger.info("Building character %s -> %s", prompt_en, character_dir)

        if dry_run:
            if include_images:
                package_character_images(name_info["name_en"], character_dir, image_dirs, dry_run=True)
            built.append(character_slug)
            continue

        character_dir.mkdir(parents=True, exist_ok=True)

        _copy_prompt(prompt_path, character_dir)
        if selection:
            audio_target, text_jp_target, text_zh_target = _copy_audio(selection, character_dir)
        else:
            _cleanup_reference_assets(character_dir)
            audio_target, text_jp_target, text_zh_target = (None, None, None)

        character_config = _build_character_config(
            character_dir=character_dir,
            prompt_text=prompt_text,
            name_info=name_info,
            audio_target=audio_target,
            text_jp_target=text_jp_target,
            text_zh_target=text_zh_target,
            quality=selection.quality if selection else None,
            no_voice=no_voice,
            tts_model=tts_model,
        )
        _save_character_config(character_config)
        if include_images:
            package_character_images(name_info["name_en"], character_dir, image_dirs)

        built.append(character_slug)

    return built


def package_existing_character_images(
    image_dir: Path,
    output_dir: Path,
    dry_run: bool = False,
    target_characters: Optional[Iterable[str]] = None,
) -> List[str]:
    if not output_dir.exists():
        logger.warning("Characters directory not found: %s", output_dir)
        return []

    image_dirs = _iter_image_dirs(image_dir)
    target_set: Optional[Set[str]] = None
    if target_characters:
        target_set = {_normalize_name(name) for name in target_characters if name and name.strip()}

    processed: List[str] = []
    for character_dir in sorted(p for p in output_dir.iterdir() if p.is_dir()):
        config_path = character_dir / "config.json"
        if not config_path.exists():
            continue
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skip %s: failed to read config.json (%s)", character_dir, exc)
            continue

        name_en = str(data.get("name_en") or character_dir.name.replace("_", " ")).strip()
        if (
            target_set
            and _normalize_name(name_en) not in target_set
            and _normalize_name(character_dir.name) not in target_set
        ):
            continue

        copied = package_character_images(name_en, character_dir, image_dirs, dry_run=dry_run)
        if copied:
            processed.append(character_dir.name)
    return processed


class CharacterBuilder:
    """构建角色配置（基于本地 prompt + voice 结果）"""

    def __init__(
        self,
        prompt_dir: str = "result-prompts",
        voice_dir: str = "result-voices",
        image_dir: str = "result-images",
        characters_dir: str = "characters",
        character_map_path: str = "umamusume_characters.json",
        character_name_overrides_path: Optional[str] = "character_name_overrides.json",
    ) -> None:
        self.prompt_dir = Path(prompt_dir)
        self.voice_dir = Path(voice_dir)
        self.image_dir = Path(image_dir)
        self.characters_dir = Path(characters_dir)
        self.character_map_path = Path(character_map_path)
        self.character_name_overrides_path = (
            Path(character_name_overrides_path) if character_name_overrides_path else None
        )

    def build_all(
        self,
        dry_run: bool = False,
        workers: int = 1,
        target_characters: Optional[Iterable[str]] = None,
        max_candidates: Optional[int] = None,
        include_images: bool = False,
        audio_review_dir: Optional[str] = None,
        reference_audio: Optional[str] = None,
        tts_model: str = "IndexTTS2",
        ranking_options: Optional[RankingOptions] = None,
        extra_voice_dirs: Optional[Iterable[str]] = None,
    ) -> List[str]:
        return build_characters(
            prompt_dir=self.prompt_dir,
            voice_dir=self.voice_dir,
            image_dir=self.image_dir,
            output_dir=self.characters_dir,
            character_map_path=self.character_map_path,
            workers=workers,
            dry_run=dry_run,
            target_characters=target_characters,
            max_candidates=max_candidates,
            include_images=include_images,
            audio_review_dir=Path(audio_review_dir) if audio_review_dir else None,
            reference_audio=Path(reference_audio) if reference_audio else None,
            tts_model=tts_model,
            ranking_options=ranking_options,
            extra_voice_dirs=tuple(Path(p) for p in (extra_voice_dirs or ())),
            character_name_overrides_path=self.character_name_overrides_path,
        )

    def package_images(
        self,
        dry_run: bool = False,
        target_characters: Optional[Iterable[str]] = None,
    ) -> List[str]:
        return package_existing_character_images(
            image_dir=self.image_dir,
            output_dir=self.characters_dir,
            dry_run=dry_run,
            target_characters=target_characters,
        )

    async def build_character(
        self,
        character_name: str,
        workers: int = 1,
        max_candidates: Optional[int] = None,
        include_images: bool = False,
    ) -> CharacterConfig:
        self.build_all(
            dry_run=False,
            workers=workers,
            target_characters=[character_name],
            max_candidates=max_candidates,
            include_images=include_images,
        )
        config_path = self.characters_dir / _slugify(character_name) / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Character config not found: {config_path}")
        data = json.loads(config_path.read_text(encoding="utf-8"))
        character = CharacterConfig(**data)
        character.character_dir = config_path.parent
        return character
