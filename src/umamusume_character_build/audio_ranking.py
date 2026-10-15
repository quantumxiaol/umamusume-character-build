"""Rule shortlist followed by leave-one-out WavLM-SV representativeness.

Relative statistics adapt voice-clone-analysis/audio/character_stats.py's
median/MAD idea. No ASR, TTS generation, or emotion model is used here.
"""
from __future__ import annotations

import logging
import json
import math
import re
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from .audio_cache import analysis_versions, cache_key, file_digest, read_cache, write_cache

if TYPE_CHECKING:
    from .audio_selection import AudioSelection

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROLETONE_ROOT = PROJECT_ROOT / "third_party" / "RoleTone"


@dataclass(frozen=True)
class RankingOptions:
    mode: str = "representative"
    speaker_candidates: int = 30
    cache_dir: Path | None = None
    model_path: Path | None = None
    device: str = "cpu"

    def __post_init__(self):
        if self.mode not in {"representative", "rules"}:
            raise ValueError("audio ranking must be representative or rules")
        if self.speaker_candidates < 5:
            raise ValueError("speaker_candidates must be at least 5")


def rule_order(item: AudioSelection):
    return (item.style_tier, item.duration_tier, -item.score, str(item.audio_path))


def distinct_candidates(items: list[AudioSelection]) -> tuple[list[AudioSelection], list[AudioSelection]]:
    """One vote per audio/text; alternate encodings/costumes must not dominate."""
    hashes, texts = {}, {}
    unique, duplicates = [], []
    for item in sorted(items, key=rule_order):
        digest = item.source_sha256 or file_digest(item.audio_path)
        text = item.reference_text
        if not text and item.text_jp:
            text = item.text_jp.read_text(encoding="utf-8-sig").strip()
        normalized = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)
        duplicate = hashes.get(digest) or (texts.get(normalized) if normalized else None)
        item = replace(item, source_sha256=digest)
        if duplicate:
            duplicates.append(replace(item, duplicate_of=str(duplicate)))
        else:
            unique.append(item)
            hashes[digest] = item.audio_path
            if normalized:
                texts[normalized] = item.audio_path
    return unique, duplicates


def relative_scores(items: list[AudioSelection]) -> list[AudioSelection]:
    if len(items) < 5:
        return items
    # Floors prevent an almost constant feature from amplifying tiny differences.
    fields = {"pitch_range_semitones": 3.0, "level_range_db": 3.0}
    distributions = {}
    for field, floor in fields.items():
        values = [getattr(item.quality, field) for item in items]
        values = [v for v in values if v is not None and math.isfinite(v)]
        if len(values) >= 5:
            center = median(values)
            scale = max(1.4826 * median(abs(v - center) for v in values), floor)
            distributions[field] = (center, scale)
    result = []
    for item in items:
        z = {}
        for field, (center, scale) in distributions.items():
            value = getattr(item.quality, field)
            if value is not None and math.isfinite(value):
                z[field] = (value - center) / scale
        # Only large deviations matter; flat pitch is not rewarded.
        penalty = -min(sum(max(abs(value) - 3, 0) * .2 for value in z.values()), .75)
        result.append(replace(item, relative_features=z,
                              score_components={**item.score_components, "role_relative_outlier": penalty}))
    return result


def peer_medians(embeddings: np.ndarray, peer_indices: list[int]) -> list[tuple[float | None, int]]:
    """Exclude self, require at least two independent peers, reject invalid vectors."""
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid speaker embeddings")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Zero speaker embedding")
    vectors = vectors / norms[:, None]
    similarities = np.clip(vectors @ vectors.T, -1, 1)
    result = []
    for i in range(len(vectors)):
        peers = [j for j in peer_indices if j != i]
        result.append((float(np.median(similarities[i, peers])) if len(peers) >= 2 else None, len(peers)))
    return result


def resolve_model_path(override: Path | None = None) -> Path:
    if override is not None:
        path = override.expanduser().resolve()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"WavLM model directory not found: {path}")
        return path
    model = ROLETONE_ROOT / "modelsweights/huggingface/hub/models--microsoft--wavlm-base-plus-sv"
    ref = model / "refs/main"
    if ref.is_file():
        path = model / "snapshots" / ref.read_text().strip()
        if (path / "config.json").is_file():
            return path.resolve()
    snapshots = sorted((model / "snapshots").glob("*/config.json"))
    if len(snapshots) == 1:
        return snapshots[0].parent.resolve()
    raise FileNotFoundError("Local WavLM-SV weights missing/ambiguous; set --speaker-model-path")


@lru_cache(maxsize=2)
def _model_signature(path: Path, stat_signature: tuple) -> str:
    # Content hash rather than just a model name; cached for subsequent characters.
    files = sorted(p for p in path.iterdir() if p.suffix in {".json", ".bin", ".safetensors"})
    return cache_key({p.name: file_digest(p) for p in files})


@lru_cache(maxsize=2)
def _scorer(path: Path, device: str, signature: str):
    # Import only the bundled scoring core, not its HTTP server dependencies.
    source = str(ROLETONE_ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    from roletone.scorer import WavLMScorer

    scorer = WavLMScorer(model=str(path), embedding_mode="xvector", device=device,
                         hf_home=ROLETONE_ROOT / "modelsweights/huggingface", local_files_only=True)
    scorer.settings = replace(scorer.settings, sample_rate=16000, trim_top_db=None)
    return scorer


def embed_candidates(items: list[AudioSelection], options: RankingOptions):
    import librosa
    import soundfile as sf
    import torch

    path = resolve_model_path(options.model_path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if "WavLMForXVector" not in config.get("architectures", []) or config.get("xvector_output_dim") != 512:
        raise ValueError("Expected a trained WavLM-SV x-vector checkpoint, not a pooled/base model")
    stat_signature = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                           for p in sorted(path.iterdir()) if p.suffix in {".json", ".bin", ".safetensors"})
    signature = _model_signature(path, stat_signature)
    preprocessing = {"version": 1, "mono": "mean", "sr": 16000, "trim": "selection_bounds",
                     "model_sha256": signature, "mode": "xvector", "device": options.device,
                     "versions": analysis_versions(),
                     "scorer_sha256": file_digest(ROLETONE_ROOT / "src/roletone/scorer.py")}
    vectors, hits = [], []
    for i, item in enumerate(items, 1):
        q = item.quality
        key = cache_key({"audio": item.source_sha256 or file_digest(item.audio_path),
                         "start": q.trim_start_sample, "end": q.trim_end_sample,
                         "preprocessing": preprocessing})
        cached = read_cache(options.cache_dir, "embeddings", key)
        vector = None
        if isinstance(cached, list):
            try:
                value = np.asarray(cached, dtype=np.float32)
                if value.shape == (512,) and np.isfinite(value).all() and np.linalg.norm(value) > 1e-8:
                    vector = value
            except (ValueError, TypeError):
                pass
        hit = vector is not None
        if vector is None:
            audio, rate = sf.read(item.audio_path, dtype="float32", always_2d=True)
            audio = audio[q.trim_start_sample:q.trim_end_sample].mean(axis=1)
            audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
            scorer = _scorer(path, options.device, signature)
            vector = scorer.embed_waveform(torch.from_numpy(audio), sample_rate=16000,
                                           source=str(item.audio_path)).embedding.numpy()
            if vector.shape != (512,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
                raise ValueError("Invalid WavLM-SV x-vector")
            write_cache(options.cache_dir, "embeddings", key, vector.tolist())
        vectors.append(vector)
        hits.append(hit)
        logger.info("RoleTone %d/%d: %s%s", i, len(items), item.audio_path.name, " (cached)" if hit else "")
    return np.stack(vectors), hits, {"model": "microsoft/wavlm-base-plus-sv", "model_path": str(path),
                                    "preprocessing": preprocessing}


def rank_candidates(items: list[AudioSelection], options: RankingOptions):
    unique, duplicates = distinct_candidates(items)
    ordered = sorted(relative_scores(unique), key=rule_order)
    info = {"requested": options.mode, "used": "rules", "status": "disabled",
            "shortlist_limit": options.speaker_candidates, "duplicate_count": len(duplicates)}
    if options.mode == "rules":
        return ordered, duplicates, info
    shortlist = ordered[:options.speaker_candidates]
    # Only lower-risk references define the role's ordinary voice; no emergency
    # switch to a pool of cries/gasps when normal candidates are scarce.
    peers = [i for i, item in enumerate(shortlist) if item.style_tier == 0]
    if len(peers) < 3:
        info.update(status="insufficient_ordinary_peers", peer_pool_size=len(peers))
        return ordered, duplicates, info
    try:
        embeddings, hits, model_info = embed_candidates(shortlist, options)
        medians = peer_medians(embeddings, peers)
        reranked = [replace(item, representativeness=score, peer_count=count, embedding_cache_hit=hit)
                    for item, (score, count), hit in zip(shortlist, medians, hits)]
        # Quality/style tiers remain decisive. Cosine is not added to rule points
        # or interpreted as a character recognition probability.
        reranked.sort(key=lambda item: (item.style_tier, item.duration_tier,
                                       -(item.representativeness if item.representativeness is not None else -1),
                                       -item.score, str(item.audio_path)))
        info.update(used="roletone", status="ranked", peer_pool_size=len(peers),
                    embedded_count=len(shortlist), embedding_cache_hits=sum(hits), **model_info)
        return reranked + ordered[len(shortlist):], duplicates, info
    except Exception as exc:
        logger.warning("RoleTone unavailable; using rule ranking for this character: %s", exc)
        info.update(status="rules_fallback", error=f"{type(exc).__name__}: {exc}")
        return ordered, duplicates, info
