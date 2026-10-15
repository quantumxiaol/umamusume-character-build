"""Deterministic, conservative screening of complete voice-cloning references.

These measurements screen recording defects and reference suitability. They do
not measure speaker identity, emotion, or downstream TTS quality.
"""
from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional, Tuple

logger = logging.getLogger(__name__)
ALGORITHM_VERSION = "clone-reference-v2"


@dataclass(frozen=True)
class TextFilterConfig:
    min_length: int = 5
    max_length: int = 180
    max_symbol_ratio: float = 0.35
    max_ellipsis_ratio: float = 0.15


@dataclass(frozen=True)
class AudioFilterConfig:
    # File length after conservative edge trimming, separate from speech length.
    min_duration: float = 8.0
    max_duration: float = 15.0
    min_effective_duration: float = 6.0
    max_silence_ratio: float = 0.35
    max_silence_sec: float = 1.2  # Internal gaps; edge silence is reported separately.
    min_rms_dbfs: float = -55.0
    max_clipping_ratio: float = 0.005
    max_clipped_run_ms: float = 3.0
    top_db: float = 45.0
    edge_pad_sec: float = 0.15
    analysis_sample_rate: int = 16000
    pitch_freq_low: float = 65.0
    pitch_freq_high: float = 1000.0
    use_vad: bool = True
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 250
    vad_min_silence_ms: int = 120
    vad_speech_pad_ms: int = 30


@dataclass(frozen=True)
class AudioQuality:
    duration: Optional[float] = None
    effective_duration: Optional[float] = None
    sample_rate: Optional[int] = None
    # Legacy diagnostic fields stay None in v2 and never affect eligibility.
    spectral_centroid: Optional[float] = None
    f0_std: Optional[float] = None
    pitch_range: Optional[float] = None
    silence_ratio: Optional[float] = None
    max_silence_sec: Optional[float] = None
    nasal_ratio: Optional[float] = None
    source_duration: Optional[float] = None
    trim_start_sample: int = 0
    trim_end_sample: Optional[int] = None
    rms_dbfs: Optional[float] = None
    peak: Optional[float] = None
    clipping_ratio: Optional[float] = None
    max_clipped_run_ms: Optional[float] = None
    level_range_db: Optional[float] = None
    pitch_range_semitones: Optional[float] = None
    voiced_fraction: Optional[float] = None
    pitch_backend: str = "not_run"
    vad_backend: str = "not_run"
    analysis_error: Optional[str] = None
    warnings: Tuple[str, ...] = ()


def _empty_quality(reason: str = "analysis_failed") -> AudioQuality:
    return AudioQuality(analysis_error=reason)


@lru_cache(maxsize=1)
def _requested_device() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except Exception:
        pass

    raw = (
        os.getenv("device")
        or os.getenv("DEVICE")
        or os.getenv("audio_device")
        or os.getenv("AUDIO_DEVICE")
        or "cpu"
    )
    return str(raw).strip().lower() or "cpu"


@lru_cache(maxsize=1)
def get_audio_analysis_device() -> str:
    # A device must not change the definition of F0 or the acceptance thresholds.
    # Silero and pYIN run on CPU; --workers parallelizes independent files.
    if _requested_device() not in {"cpu", "auto"}:
        logger.info("Audio screening uses CPU Silero/pYIN for consistent results across devices.")
    return "cpu"


def is_valid_japanese_text(text: str, config: TextFilterConfig | None = None) -> Tuple[bool, str]:
    cfg = config or TextFilterConfig()
    cleaned = text.strip()
    if not cleaned:
        return False, "empty"
    if len(cleaned) < cfg.min_length:
        return False, "too_short"
    if len(cleaned) > cfg.max_length:
        return False, "too_long"
    if not re.search(r"[ぁ-んァ-ン一-龯]", cleaned):
        return False, "not_japanese"
    if len(re.findall(r"[…—～.。、]", cleaned)) / len(cleaned) > cfg.max_symbol_ratio:
        return False, "too_many_symbols"
    if (cleaned.count("…") + cleaned.count("...")) / len(cleaned) > cfg.max_ellipsis_ratio:
        return False, "too_many_ellipsis"
    if re.search(r"(?:ラララ|ルルル|ららら|るるる)", cleaned):
        return False, "humming_or_singing"
    if re.search(r"([ぁ-んァ-ン])\1{2,}", cleaned):
        return False, "repetitive_kana"
    # Kana-only sentences, あの景色, and lexical long vowels are ordinary Japanese.
    return True, "ok"


def quality_reason(
    quality: AudioQuality,
    config: AudioFilterConfig | None = None,
    pitch_backend: Optional[str] = None,
) -> Optional[str]:
    cfg = config or AudioFilterConfig()
    if quality.analysis_error:
        return quality.analysis_error
    required = (quality.duration, quality.effective_duration, quality.sample_rate,
                quality.silence_ratio, quality.max_silence_sec, quality.rms_dbfs,
                quality.clipping_ratio, quality.max_clipped_run_ms)
    if any(v is None or not math.isfinite(v) for v in required):
        return "analysis_incomplete"
    if quality.sample_rate <= 0 or quality.duration <= 0:
        return "invalid_audio"
    if not cfg.min_duration <= quality.duration <= cfg.max_duration:
        return "duration_out_of_range"
    if quality.effective_duration < cfg.min_effective_duration:
        return "insufficient_speech"
    if not 0 <= quality.effective_duration <= quality.duration:
        return "invalid_speech_duration"
    if not 0 <= quality.silence_ratio <= 1 or quality.max_silence_sec < 0:
        return "invalid_silence_metrics"
    if quality.silence_ratio > cfg.max_silence_ratio:
        return "too_much_silence"
    if quality.max_silence_sec > cfg.max_silence_sec:
        return "long_silence_gap"
    if quality.rms_dbfs < cfg.min_rms_dbfs:
        return "near_silent_audio"
    if quality.peak is not None and quality.peak > 1.0:
        return "out_of_pcm_range"
    if (quality.clipping_ratio > cfg.max_clipping_ratio
            or quality.max_clipped_run_ms >= cfg.max_clipped_run_ms):
        return "clipped_audio"
    return None


@lru_cache(maxsize=1)
def _silero_vad_model():
    from silero_vad import load_silero_vad
    return load_silero_vad()


def _speech_intervals(samples, sample_rate: int, cfg: AudioFilterConfig):
    import librosa
    import numpy as np
    warnings = ()
    if cfg.use_vad:
        try:
            import torch
            from silero_vad import get_speech_timestamps
            work = librosa.resample(samples, orig_sr=sample_rate, target_sr=16000) if sample_rate != 16000 else samples
            timestamps = get_speech_timestamps(
                torch.as_tensor(work, dtype=torch.float32, device="cpu"),
                _silero_vad_model(), sampling_rate=16000,
                threshold=cfg.vad_threshold,
                min_speech_duration_ms=cfg.vad_min_speech_ms,
                min_silence_duration_ms=cfg.vad_min_silence_ms,
                speech_pad_ms=cfg.vad_speech_pad_ms, return_seconds=False,
            )
            # Integer timestamps avoid Silero's default 0.1-second rounding.
            intervals = [(max(0, round(t["start"] * sample_rate / 16000)),
                          min(len(samples), round(t["end"] * sample_rate / 16000))) for t in timestamps]
            return intervals, "silero", warnings
        except Exception as exc:
            logger.warning("Silero VAD unavailable; using energy intervals: %s", exc)
            warnings = ("vad_fallback_energy_is_not_speech_detection",)
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-8:
        return [], "amplitude", warnings
    intervals = librosa.effects.split(samples, top_db=30, frame_length=1024, hop_length=256)
    return [(int(start), int(end)) for start, end in intervals], "amplitude", warnings


def _interval_stats(intervals, num_samples: int, sample_rate: int):
    duration = num_samples / sample_rate
    if not intervals:
        return 0.0, 1.0, duration
    speech = sum(end - start for start, end in intervals) / sample_rate
    internal_gap = max(((nxt[0] - prev[1]) / sample_rate
                        for prev, nxt in zip(intervals, intervals[1:])), default=0.0)
    return speech, max(0.0, min(1.0, 1.0 - speech / duration)), internal_gap


def _pitch_features(samples, sample_rate: int, cfg: AudioFilterConfig, intervals=None):
    import librosa
    import numpy as np
    hop = 160
    f0, voiced, probability = librosa.pyin(
        samples, sr=sample_rate, fmin=cfg.pitch_freq_low, fmax=cfg.pitch_freq_high,
        frame_length=1024, hop_length=hop,
    )
    speech_mask = np.ones(f0.shape, dtype=bool)
    if intervals is not None:
        centers = np.arange(len(f0)) * hop
        speech_mask[:] = False
        for start, end in intervals:
            speech_mask |= (centers >= start) & (centers < end)
    valid = f0[voiced & (probability >= 0.3) & speech_mask & np.isfinite(f0) & (f0 > 0)]
    fraction = float(len(valid) / max(1, np.count_nonzero(speech_mask)))
    if len(valid) < 5:
        return None, None, None, fraction
    relative = 12 * np.log2(valid / np.median(valid))
    return (float(np.std(valid)), float(np.quantile(valid, .9) - np.quantile(valid, .1)),
            float(np.quantile(relative, .9) - np.quantile(relative, .1)), fraction)


def _pitch_stats(samples, sample_rate: int) -> Tuple[Optional[float], Optional[float]]:
    # Public diagnostic helper also honours the supplied rate.
    import librosa
    cfg = AudioFilterConfig()
    work = librosa.resample(samples, orig_sr=sample_rate, target_sr=cfg.analysis_sample_rate)
    std, span, _, _ = _pitch_features(work, cfg.analysis_sample_rate, cfg)
    return std, span


def analyze_audio(audio_path: str, config: AudioFilterConfig | None = None) -> Tuple[AudioQuality, Optional[str]]:
    import numpy as np
    cfg = config or AudioFilterConfig()
    try:
        import librosa
        import soundfile as sf
        # A file shorter than the minimum cannot become eligible by trimming.
        info = sf.info(audio_path)
        if info.duration < cfg.min_duration:
            q = AudioQuality(duration=info.duration, source_duration=info.duration,
                             sample_rate=info.samplerate, analysis_error="duration_out_of_range")
            return q, quality_reason(q, cfg)
        channels, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if not channels.size:
            return _empty_quality("empty_audio"), "empty_audio"
        if not np.all(np.isfinite(channels)):
            return _empty_quality("nonfinite_audio"), "nonfinite_audio"
        samples = channels.mean(axis=1)
        peak = float(np.max(np.abs(channels)))
        if peak < 1e-8 or float(np.max(np.abs(samples))) < 1e-8:
            return _empty_quality("silent_audio"), "silent_audio"
        _, bounds = librosa.effects.trim(samples, top_db=cfg.top_db, frame_length=1024, hop_length=256)
        pad = round(sample_rate * cfg.edge_pad_sec)
        start, end = max(0, int(bounds[0]) - pad), min(len(samples), int(bounds[1]) + pad)
        trimmed = samples[start:end]
        clipped = np.any(np.abs(channels[start:end]) >= .999, axis=1)
        edges = np.diff(np.r_[False, clipped, False].astype(np.int8))
        runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        q = AudioQuality(duration=len(trimmed) / sample_rate, source_duration=len(samples) / sample_rate,
                         sample_rate=sample_rate, trim_start_sample=start, trim_end_sample=end,
                         peak=peak, rms_dbfs=float(20 * np.log10(max(float(np.sqrt(np.mean(trimmed ** 2))), 1e-12))),
                         clipping_ratio=float(np.mean(clipped)),
                         max_clipped_run_ms=float(np.max(runs, initial=0) / sample_rate * 1000))
        # Duration and obvious recording defects do not need expensive F0 extraction.
        if not cfg.min_duration <= q.duration <= cfg.max_duration:
            return replace(q, analysis_error="duration_out_of_range"), "duration_out_of_range"
        if q.rms_dbfs < cfg.min_rms_dbfs:
            return replace(q, analysis_error="near_silent_audio"), "near_silent_audio"
        if q.peak > 1.0:
            return replace(q, analysis_error="out_of_pcm_range"), "out_of_pcm_range"
        if q.clipping_ratio > cfg.max_clipping_ratio or q.max_clipped_run_ms >= cfg.max_clipped_run_ms:
            return replace(q, analysis_error="clipped_audio"), "clipped_audio"
        rate = cfg.analysis_sample_rate
        work = librosa.resample(trimmed, orig_sr=sample_rate, target_sr=rate)
        intervals, backend, warnings = _speech_intervals(work, rate, cfg)
        speech, silence, gap = _interval_stats(intervals, len(work), rate)
        # Account for resampling rounding; never report more speech than audio.
        q = replace(q, effective_duration=min(speech, q.duration), silence_ratio=silence,
                    max_silence_sec=gap, vad_backend=backend, warnings=warnings)
        reason = quality_reason(q, cfg)
        if reason:
            return q, reason
        try:
            std, span, semitones, fraction = _pitch_features(work, rate, cfg, intervals)
            q = replace(q, f0_std=std, pitch_range=span, pitch_range_semitones=semitones,
                        voiced_fraction=fraction, pitch_backend="librosa.pyin")
            if std is None:
                q = replace(q, warnings=q.warnings + ("unreliable_pitch",))
        except Exception as exc:
            logger.warning("Pitch analysis failed for %s: %s", audio_path, exc)
            q = replace(q, pitch_backend="failed", warnings=q.warnings + ("pitch_analysis_failed",))
        rms = librosa.feature.rms(y=work, frame_length=640, hop_length=160)[0]
        centers = np.arange(len(rms)) * 160
        speech_mask = np.zeros(len(rms), dtype=bool)
        for a, b in intervals:
            speech_mask |= (centers >= a) & (centers < b)
        db = 20 * np.log10(np.maximum(rms[speech_mask], 1e-12))
        if len(db):
            db = db[db >= np.max(db) - 35]
            q = replace(q, level_range_db=float(np.quantile(db, .9) - np.quantile(db, .1)))
        return q, quality_reason(q, cfg)
    except Exception as exc:
        logger.warning("Audio analysis failed for %s: %s", audio_path, exc)
        return _empty_quality(), "analysis_failed"


def audio_score_components(quality: AudioQuality) -> dict[str, float]:
    """Small, bounded suitability terms; no timbre or loudness bonuses."""
    duration = quality.duration or 0.0
    return {
        "duration": 4.0 if 10 <= duration <= 15 else max(0.0, 4 - min(abs(duration - 10), abs(duration - 15))),
        "speech_amount": min((quality.effective_duration or 0) / 8, 1.0) * 2,
        "silence": -(quality.silence_ratio or 0) * 2,
        "internal_pause": -(quality.max_silence_sec or 0) * .8,
        "level_variation": -min(max((quality.level_range_db or 0) - 22, 0) / 8, 1.5),
        "pitch_variation": -min(max((quality.pitch_range_semitones or 0) - 18, 0) / 8, 1.0),
        "analysis_confidence": -min(len(quality.warnings) * .5, 1.0),
    }


def score_audio(quality: AudioQuality, config: AudioFilterConfig | None = None,
                pitch_backend: Optional[str] = None) -> float:
    return sum(audio_score_components(quality).values())
