"""Rank complete references and retain a reviewable audit of the decision."""
from __future__ import annotations

import csv
import json
import logging
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Optional

from .quality_filter import (
    ALGORITHM_VERSION, AudioFilterConfig, AudioQuality, analyze_audio,
    audio_score_components, is_valid_japanese_text,
    quality_reason,
)
from .audio_cache import analysis_versions, cache_key, file_digest, read_cache, write_cache
from .audio_ranking import RankingOptions, rank_candidates
from .voice_sources import ReferenceChoice

logger = logging.getLogger(__name__)
SELECTION_VERSION = "clone-reference-v3"
FALLBACK_CONFIG = AudioFilterConfig(min_duration=6.0, max_duration=18.0, min_effective_duration=4.5)


@dataclass(frozen=True)
class AudioSelection:
    audio_path: Path
    text_jp: Optional[Path] = None
    text_zh: Optional[Path] = None
    quality: AudioQuality = field(default_factory=AudioQuality)
    audio_issue: Optional[str] = None
    score_components: dict[str, float] = field(default_factory=dict)
    text_issues: tuple[str, ...] = ()
    source_sha256: Optional[str] = None
    reference_text: str = ""
    style_tier: int = 0
    duration_tier: int = 0
    relative_features: dict[str, float] = field(default_factory=dict)
    representativeness: Optional[float] = None
    peer_count: int = 0
    duplicate_of: Optional[str] = None
    quality_cache_hit: bool = False
    embedding_cache_hit: bool = False

    @property
    def score(self) -> float:
        return sum(self.score_components.values())


def _find_text_files(audio_path: Path) -> tuple[Optional[Path], Optional[Path]]:
    jp = audio_path.with_name(f"{audio_path.stem}_jp.txt")
    zh = audio_path.with_name(f"{audio_path.stem}_zh.txt")
    bare = audio_path.with_suffix(".txt")
    ja = audio_path.with_name(f"{audio_path.stem}_ja.txt")
    if not jp.is_file() and ja.is_file():
        jp = ja
    if not jp.is_file() and bare.is_file():
        jp = bare
    return jp if jp.is_file() else None, zh if zh.is_file() else None


def _reference_text_style_score(text: str) -> float:
    # Punctuation is weak evidence, not an emotion classifier. In particular,
    # トレーナー, ハロウィン, 嬉しい, and あの景色 are not defects.
    score = -min(text.count("!") + text.count("！"), 3) * .15
    score -= min(text.count("?") + text.count("？"), 2) * .05
    score -= min(text.count("…") + text.count("..."), 4) * .15
    score -= min(len(re.findall(r"[♪♡♥]", text)), 2) * .5
    score -= min(len(re.findall(r"[ー〜～]{2,}", text)), 2) * .5
    score -= min(len(re.findall(r"([ぁ-んァ-ン])(?:[、,・]\1)+", text)), 2) * .8
    return max(score, -4.0)


def _vocalization_score(text: str) -> float:
    # Standalone written laughs/gasps are more direct evidence than semantic
    # emotion words. Boundaries prevent matching ordinary words or sentence ends.
    boundary = r"(?:^|[。、…！？!?\s])"
    laughs = re.findall(boundary + r"(?:ふふ+|あっ?はっ?は[はっ]*|えへへ+|へへ+)", text)
    gasps = re.findall(boundary + r"[ぁ-んァ-ンー〜～]{1,8}[っッ](?=$|[。、…！？!?\s])", text)
    reactions = re.findall(boundary + r"(?:う[ぅう]+|はぁ+|ふぅ+|くしゅん|へっくしょん|うお[ぉお]+|きゃ[ぁあ]+)"
                           r"[ー〜～]*(?=$|[。、…！？!?\s])", text)
    return -min(len(laughs) * .7 + len(gasps) * .8 + len(reactions) * .8, 2.0)


def _speech_rate_score(text: str, effective_duration: Optional[float]) -> float:
    if not effective_duration:
        return 0.0
    # Mixed kanji/kana character counts are not mora counts. Only flag extremes.
    rate = len(re.findall(r"[0-9A-Za-zぁ-んァ-ン一-龯々]", text)) / effective_duration
    return -1.0 if rate < 1.5 or rate > 12 else 0.0


def _evaluate_candidate(audio_path: Path, cache_dir: Optional[Path] = None) -> AudioSelection:
    jp, zh = _find_text_files(audio_path)
    try:
        text = jp.read_text(encoding="utf-8-sig").strip() if jp else ""
    except (OSError, UnicodeError):
        return AudioSelection(audio_path, jp, zh, audio_issue="unreadable_reference_text")
    if not text:
        return AudioSelection(audio_path, jp, zh, audio_issue="missing_reference_text")

    digest = file_digest(audio_path)
    key = cache_key({"audio": digest, "algorithm": ALGORITHM_VERSION, "selection": SELECTION_VERSION,
                     "config": asdict(FALLBACK_CONFIG), "versions": analysis_versions()})
    cached = read_cache(cache_dir, "quality", key)
    quality = None
    if isinstance(cached, dict):
        try:
            quality = AudioQuality(**{**cached, "warnings": tuple(cached.get("warnings", ()))})
            if quality_reason(quality, FALLBACK_CONFIG):
                quality = None
        except (TypeError, ValueError):
            quality = None
    hit = quality is not None
    if quality is None:
        quality, issue = analyze_audio(str(audio_path), FALLBACK_CONFIG)
        if issue is None and not quality.warnings:
            write_cache(cache_dir, "quality", key, asdict(quality))
    else:
        issue = None
    # The relaxed speech minimum is reserved for genuinely short fallback clips.
    if issue is None and quality.duration >= 8 and quality.effective_duration < 6:
        issue = "insufficient_speech"
    valid_text, text_reason = is_valid_japanese_text(text)
    text_issues = [] if valid_text else [text_reason]
    text_penalties = {"humming_or_singing": 2.0, "repetitive_kana": 1.5,
                      "too_many_symbols": 1.0, "too_many_ellipsis": 1.0}
    components = audio_score_components(quality)
    components["text_form"] = 0.0 if valid_text else -text_penalties.get(text_reason, .5)
    components["text_style"] = _reference_text_style_score(text)
    components["vocalizations"] = _vocalization_score(text)
    components["speech_rate"] = _speech_rate_score(text, quality.effective_duration)
    sentences = [re.sub(r"\s+", "", part) for part in re.split(r"[。！？!?\n]+", text) if part.strip()]
    repeated = len(sentences) != len(set(sentences))
    components["repeated_text"] = -1.5 if repeated else 0.0
    if repeated:
        text_issues.append("repeated_sentence_check_transcript")
    if components["vocalizations"] < 0:
        text_issues.append("written_laugh_or_gasp")
    written_yawn = bool(re.search(r"(?:^|[。、…！？!?\s])(?:ふ[あぁ]+|ふわぁ+|はあぁ+)", text))
    if written_yawn:
        text_issues.append("written_yawn_check_delivery")
        components["written_yawn"] = -1.0
    # Game context is a small prior; ordinary dialogue still wins on suitability.
    name = audio_path.name.lower()
    components["source_context"] = .3 if "_home_" in name else -.3 if "_live_" in name else 0.0
    style_tier = int(components["vocalizations"] < 0 or written_yawn or repeated
                     or text_reason in {"humming_or_singing", "repetitive_kana"}
                     or components["text_style"] <= -2)
    duration_tier = int(not 8 <= (quality.duration or 0) <= 15)
    return AudioSelection(audio_path, jp, zh, quality, issue, components, tuple(text_issues),
                          source_sha256=digest, reference_text=text, style_tier=style_tier,
                          duration_tier=duration_tier, quality_cache_hit=hit)


def export_reference(selection: AudioSelection, directory: Path) -> tuple[Path, Optional[Path], Optional[Path]]:
    """Export exactly the edge-trimmed interval that was scored, without DSP."""
    import soundfile as sf

    directory.mkdir(parents=True, exist_ok=True)
    q = selection.quality
    audio, sample_rate = sf.read(selection.audio_path, dtype="float32", always_2d=True)
    start, end = q.trim_start_sample, q.trim_end_sample or len(audio)
    # PCM export avoids another lossy encoding. Preserve the original channels/rate.
    target = directory / "reference.wav"
    sf.write(target, audio[start:end], sample_rate, subtype="PCM_24")
    jp_target = directory / "reference_jp.txt" if selection.text_jp else None
    zh_target = directory / "reference_zh.txt" if selection.text_jp or selection.text_zh else None
    if jp_target:
        shutil.copy2(selection.text_jp, jp_target)
    if zh_target:
        if selection.text_zh:
            shutil.copy2(selection.text_zh, zh_target)
        else:
            zh_target.write_text("", encoding="utf-8")
    return target, jp_target, zh_target


def _report_row(selection: AudioSelection, rank: Optional[int]) -> dict:
    try:
        digest = selection.source_sha256 or file_digest(selection.audio_path)
    except OSError:
        digest = None
    try:
        text = selection.text_jp.read_text(encoding="utf-8", errors="replace").strip() if selection.text_jp else None
    except OSError:
        text = None
    return {
        "source": str(selection.audio_path.resolve()),
        "source_sha256": digest,
        "rank": rank,
        "eligible": selection.audio_issue is None,
        "duplicate_of": selection.duplicate_of,
        "rejection_reason": selection.audio_issue,
        "text_issues": list(selection.text_issues),
        "score": round(selection.score, 6) if selection.audio_issue is None else None,
        "score_components": selection.score_components,
        "score_kind": "rules_only_not_final_rank",
        "style_tier": selection.style_tier,
        "duration_tier": selection.duration_tier,
        "relative_features": selection.relative_features,
        "representativeness_cosine": selection.representativeness,
        "peer_count": selection.peer_count,
        "quality_cache_hit": selection.quality_cache_hit,
        "embedding_cache_hit": selection.embedding_cache_hit,
        "quality": asdict(selection.quality),
        "reference_text": text,
        "text_jp_path": str(selection.text_jp.resolve()) if selection.text_jp else None,
        "text_zh_path": str(selection.text_zh.resolve()) if selection.text_zh else None,
    }


def _select_best_audio(
    voice_dir: Path,
    max_candidates: Optional[int] = None,
    workers: int = 1,
    report_path: Optional[Path] = None,
    review_dir: Optional[Path] = None,
    reference_audio: Optional[Path] = None,
    ranking_options: Optional[RankingOptions] = None,
    extra_voice_dirs: tuple[Path, ...] = (),
    choice: ReferenceChoice | None = None,
) -> Optional[AudioSelection]:
    import soundfile as sf

    started = time.perf_counter()
    if max_candidates is not None and max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if review_dir and review_dir.exists():
        raise FileExistsError(f"Use a new audio review directory: {review_dir}")
    cfg = AudioFilterConfig()
    options = ranking_options or RankingOptions()
    roots = (voice_dir, *extra_voice_dirs)
    # Recursive scanning also accepts the exploration project's story subfolders.
    paths = sorted({p.resolve() for root in roots if root.is_dir() for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg", ".m4a"}})
    if reference_audio:
        choice = None
        reference_audio = reference_audio.resolve()
        if not reference_audio.is_file():
            raise ValueError(f"Reference audio does not exist: {reference_audio}")
        # Explicit choices bypass ranking, but still must pass recording/text gates.
        paths = [reference_audio]
    if choice and choice.path not in paths:
        raise ValueError(f"Saved reference missing from this character's voice sources: {choice.path}")
    selections: list[AudioSelection] = []
    pending = []
    for path in paths:
        try:
            info = sf.info(path)
            if info.duration < FALLBACK_CONFIG.min_duration:
                q = AudioQuality(duration=info.duration, source_duration=info.duration,
                                 sample_rate=info.samplerate, analysis_error="duration_out_of_range")
                selections.append(AudioSelection(path, quality=q, audio_issue="duration_out_of_range"))
            else:
                pending.append((path, info.duration))
        except Exception:
            selections.append(AudioSelection(path, quality=AudioQuality(analysis_error="analysis_failed"),
                                             audio_issue="analysis_failed"))
    pending.sort(key=lambda item: (not cfg.min_duration <= item[1] <= cfg.max_duration,
                                   abs(item[1] - 12), str(item[0])))
    if max_candidates is not None:
        if choice:
            # Keep the auditioned take inside the budget, preserving the other candidates' order.
            pending.sort(key=lambda item: item[0] != choice.path)
        for path, _ in pending[max_candidates:]:
            selections.append(AudioSelection(path, audio_issue="candidate_limit"))
        pending = pending[:max_candidates]
    candidates = [path for path, _ in pending]
    logger.info("Analyzing %d of %d audio files in %s after duration screening", len(candidates), len(paths), voice_dir.name)
    evaluator = partial(_evaluate_candidate, cache_dir=options.cache_dir) if options.cache_dir else _evaluate_candidate
    if workers > 1 and len(candidates) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            selections.extend(pool.map(evaluator, candidates))
    else:
        selections.extend(evaluator(path) for path in candidates)

    # Failed/incomplete analyses never become eligible by re-evaluation.
    analyzed_at = time.perf_counter()
    valid = [s for s in selections if s.audio_issue is None]
    if reference_audio:
        duplicates = []
        ranking = {"requested": options.mode, "used": "manual", "status": "manual"}
    else:
        valid, duplicates, ranking = rank_candidates(valid, options)
    ranking["elapsed_seconds"] = round(time.perf_counter() - analyzed_at, 3)
    selected = valid[0] if valid else None
    if choice:
        selected = next((s for s in (*valid, *duplicates) if s.audio_path == choice.path), None)
        if selected is None:
            reason = next(s.audio_issue for s in selections if s.audio_path == choice.path)
            raise ValueError(f"Saved reference is ineligible: {choice.path} ({reason})")
        if (selected.source_sha256 != choice.audio_sha256 or not selected.text_jp
                or file_digest(selected.text_jp) != choice.text_sha256):
            raise ValueError(f"Saved reference audio or Japanese transcript changed: {choice.path}")
    for rank, item in enumerate(valid[:5], 1):
        logger.info("Reference #%d: %s (score=%.3f, duration=%.2fs, speech=%.2fs)",
                    rank, item.audio_path.name, item.score, item.quality.duration, item.quality.effective_duration)
        # Paths are useful even without --verbose; model diagnostics remain logs.
        print(f"  Reference #{rank}: {item.audio_path.resolve()}")
    print(f"  Audio ranking: {ranking['used']} ({ranking['status']})")
    if choice:
        print(f"  Using auditioned reference: {choice.path}")
    if not selected:
        logger.warning("No eligible clone reference in %s; leaving no_voice=true", voice_dir)
    if reference_audio and selected is None:
        raise ValueError(f"Explicit reference is ineligible: {reference_audio} ({selections[0].audio_issue})")
    if report_path or review_dir:
        ranks = {s.audio_path: i for i, s in enumerate(valid, 1)}
        report = {
            "algorithm_version": SELECTION_VERSION,
            "analysis_device": "cpu",
            "config": asdict(cfg),
            "fallback_config": asdict(FALLBACK_CONFIG),
            "ranking": ranking,
            "source_directories": [str(root.resolve()) for root in roots],
            "selection_mode": "manual" if reference_audio else "automatic",
            "status": "selected" if selected else "no_eligible_audio",
            "selected_source": str(selected.audio_path.resolve()) if selected else None,
            "candidate_count": len(paths), "analyzed_count": len(candidates),
            "eligible_count": len(valid) + len(duplicates), "unique_eligible_count": len(valid),
            "quality_cache_hits": sum(s.quality_cache_hit for s in selections),
            "analysis_elapsed_seconds": round(analyzed_at - started, 3),
            "top5": [_report_row(s, ranks[s.audio_path]) for s in valid[:5]],
            "candidates": [_report_row(s, ranks.get(s.audio_path)) for s in
                           [*valid, *duplicates, *(s for s in selections if s.audio_issue is not None)]],
        }
        if choice:
            report["selection_mode"] = "curated"
            report["selected_rank"] = ranks.get(choice.path)
        if review_dir:
            # Use a new directory for each review; never mix stale ranked audio into it.
            review_dir.mkdir(parents=True, exist_ok=False)
            for rank, item in enumerate(valid[:5], 1):
                export_reference(item, review_dir / f"{rank:02d}_{item.audio_path.stem}")
            (review_dir / "audio_selection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            # A compact, portable shortlist; all paths refer to original assets.
            with report_path.with_name("audio_top5.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                fields = ["rank", "source", "text_jp_path", "representativeness_cosine", "score",
                          "style_tier", "duration_tier", "reference_text"]
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(report["top5"])
            print(f"  Audio report: {report_path.resolve()}")
    return selected
