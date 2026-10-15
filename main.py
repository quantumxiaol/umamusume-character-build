from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

try:
    from umamusume_character_build import CharacterBuilder
    from umamusume_character_build.quality_filter import get_audio_analysis_device
    from umamusume_character_build.audio_ranking import RankingOptions
except ModuleNotFoundError:
    project_root = Path(__file__).resolve().parent
    src_path = project_root / "src"
    if src_path.exists():
        sys.path.insert(0, str(src_path))
    from umamusume_character_build import CharacterBuilder
    from umamusume_character_build.quality_filter import get_audio_analysis_device
    from umamusume_character_build.audio_ranking import RankingOptions


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Umamusume character cards from local prompt/voice results.")
    parser.add_argument(
        "--character",
        "-c",
        dest="characters",
        action="append",
        help="Build only this character (can be passed multiple times). Example: -c 'Admire Vega'",
    )
    parser.add_argument("--prompt-dir", default="result-prompts", help="Prompt directory path")
    parser.add_argument("--voice-dir", default="result-voices", help="Voice directory path")
    parser.add_argument("--extra-voice-dir", action="append", default=[], help="Additional voice root (repeatable); accepts English or ID-Japanese character directories")
    parser.add_argument("--image-dir", default="result-images", help="Image directory path")
    parser.add_argument("--characters-dir", default="characters", help="Character output directory path")
    parser.add_argument("--character-map-path", default="umamusume_characters.json", help="Character map json path")
    parser.add_argument(
        "--name-overrides",
        "--character-name-overrides-path",
        dest="character_name_overrides_path",
        default="character_name_overrides.json",
        help="Optional cn-to-en character name overrides json path",
    )
    parser.add_argument("--workers", type=int, default=1, help="Worker count for audio analysis")
    parser.add_argument("--max-candidates", type=int, default=None, help="Limit rule analysis after excluding files shorter than 6s; prefer 8-15s near 12s")
    parser.add_argument("--audio-review-dir", help="Export the top 5 references and scores per character to a new review directory")
    parser.add_argument("--audio-ranking", choices=["representative", "rules"], default="representative", help="Rerank a rule shortlist with local RoleTone (default), or use rules alone")
    parser.add_argument("--speaker-candidates", type=int, default=30, help="Maximum candidates embedded by RoleTone after rules/deduplication (default: 30)")
    parser.add_argument("--speaker-model-path", help="Local WavLM-SV snapshot directory; defaults to weights bundled with third_party/RoleTone")
    parser.add_argument("--speaker-device", default="cpu", help="RoleTone device, e.g. cpu (default), mps, cuda; does not change rule analysis")
    parser.add_argument("--audio-cache-dir", default=".cache/audio-selection", help="Content-addressed quality and embedding cache; dry-run never writes it")
    parser.add_argument("--reference-audio", help="Use this reference instead of ranking (requires exactly one -c; quality gates still apply)")
    parser.add_argument("--tts-model", default="IndexTTS2", help="Model name written to voice_config (default: IndexTTS2, preserving the existing contract)")
    parser.add_argument("--include-images", action="store_true", help="Package Jsf/Zf character images during build")
    parser.add_argument("--images-only", action="store_true", help="Only package images for already built characters")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be built")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logs")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.max_candidates is not None and args.max_candidates <= 0:
        parser.error("--max-candidates must be positive")
    if args.speaker_candidates < 5:
        parser.error("--speaker-candidates must be at least 5")
    if args.reference_audio and (not args.characters or len(args.characters) != 1 or args.images_only):
        parser.error("--reference-audio requires exactly one -c and cannot be used with --images-only")
    return args


def _setup_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")


def _run_build(args: argparse.Namespace) -> List[str]:
    builder = CharacterBuilder(
        prompt_dir=args.prompt_dir,
        voice_dir=args.voice_dir,
        image_dir=args.image_dir,
        characters_dir=args.characters_dir,
        character_map_path=args.character_map_path,
        character_name_overrides_path=args.character_name_overrides_path,
    )
    target_characters: Optional[List[str]] = args.characters if args.characters else None
    if args.images_only:
        return builder.package_images(
            dry_run=args.dry_run,
            target_characters=target_characters,
        )
    return builder.build_all(
        dry_run=args.dry_run,
        workers=args.workers,
        target_characters=target_characters,
        max_candidates=args.max_candidates,
        include_images=args.include_images,
        audio_review_dir=args.audio_review_dir,
        reference_audio=args.reference_audio,
        tts_model=args.tts_model,
        ranking_options=RankingOptions(mode=args.audio_ranking, speaker_candidates=args.speaker_candidates,
                                       cache_dir=Path(args.audio_cache_dir),
                                       model_path=Path(args.speaker_model_path) if args.speaker_model_path else None,
                                       device=args.speaker_device),
        extra_voice_dirs=args.extra_voice_dir,
    )


def main() -> None:
    args = _parse_args()
    _setup_logging(args.verbose)
    if args.verbose:
        logging.getLogger(__name__).info("Audio analysis device: %s", get_audio_analysis_device())
    results = _run_build(args)
    if results:
        action = "Packaged images for" if args.images_only else "Built"
        print(f"{action} {len(results)} character(s): {', '.join(results)}")
    else:
        print("No characters were processed.")


if __name__ == "__main__":
    main()
