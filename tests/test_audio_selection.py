from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umamusume_character_build.audio_cache import file_digest
from umamusume_character_build.audio_ranking import RankingOptions
from umamusume_character_build.audio_selection import (
    AudioSelection, _evaluate_candidate, _reference_text_style_score,
    _select_best_audio, _vocalization_score, export_reference,
)
from umamusume_character_build.character_builder import _build_character_config, _copy_audio, build_characters
from umamusume_character_build.quality_filter import (
    AudioFilterConfig, AudioQuality, _empty_quality, _interval_stats,
    _pitch_stats, _speech_intervals, analyze_audio, is_valid_japanese_text,
    quality_reason, score_audio,
)


def valid_quality(**changes):
    return replace(AudioQuality(duration=10, effective_duration=8, sample_rate=16000,
                                silence_ratio=.2, max_silence_sec=.5, rms_dbfs=-22,
                                clipping_ratio=0, max_clipped_run_ms=0), **changes)


def write_audio(path, duration=10, rate=16000, data=None):
    if data is None:
        data = .1 * np.sin(2 * np.pi * 220 * np.arange(round(duration * rate)) / rate)
    sf.write(path, data, rate, subtype="FLOAT")
    path.with_suffix(".txt").write_text("今日は予定を確認してから、いつものコースを走ります。", encoding="utf-8")
    return path


class QualityTest(unittest.TestCase):
    def test_missing_failed_and_nonfinite_metrics_never_pass(self):
        self.assertEqual(quality_reason(_empty_quality()), "analysis_failed")
        self.assertEqual(quality_reason(AudioQuality()), "analysis_incomplete")
        self.assertEqual(quality_reason(valid_quality(duration=float("nan"))), "analysis_incomplete")

    def test_file_and_speech_duration_are_separate(self):
        self.assertIsNone(quality_reason(valid_quality(duration=8.5, effective_duration=6.2,
                                                      silence_ratio=1-6.2/8.5)))
        self.assertEqual(quality_reason(valid_quality(duration=7.9)), "duration_out_of_range")
        self.assertEqual(quality_reason(valid_quality(effective_duration=5.9)), "insufficient_speech")

    def test_natural_timbre_and_flat_pitch_do_not_change_score_or_eligibility(self):
        q = valid_quality(spectral_centroid=500, nasal_ratio=4, f0_std=0, pitch_range=0)
        self.assertIsNone(quality_reason(q))
        self.assertEqual(score_audio(q), score_audio(valid_quality(spectral_centroid=6000,
                                                                  nasal_ratio=.1, f0_std=200, pitch_range=400)))

    def test_pitch_statistics_are_invariant_to_source_sample_rate(self):
        results = []
        for rate in (22050, 48000):
            t = np.arange(round(rate * 1.5)) / rate
            freq = 240 + 40 * np.sin(2*np.pi*2*t)
            audio = (.2 * np.sin(2*np.pi*np.cumsum(freq)/rate)).astype(np.float32)
            results.append(_pitch_stats(audio, rate))
        for std, span in results:
            self.assertGreater(std, 20)
            self.assertLess(std, 40)
            self.assertGreater(span, 55)
        np.testing.assert_allclose(results[0], results[1], atol=3)

    def test_internal_gap_excludes_edge_silence(self):
        speech, ratio, gap = _interval_stats([(16000, 64000), (72000, 144000)], 160000, 16000)
        self.assertEqual(speech, 7.5)
        self.assertEqual(ratio, .25)
        self.assertEqual(gap, .5)

    def test_vad_preserves_sub_tenth_second_boundaries(self):
        with patch("silero_vad.get_speech_timestamps", return_value=[{"start": 123, "end": 3456}]) as vad, \
                patch("umamusume_character_build.quality_filter._silero_vad_model", return_value=object()):
            intervals, backend, warnings = _speech_intervals(np.zeros(16000, dtype=np.float32), 16000, AudioFilterConfig())
        self.assertEqual(intervals, [(123, 3456)])
        self.assertFalse(vad.call_args.kwargs["return_seconds"])
        self.assertEqual(backend, "silero")
        self.assertFalse(warnings)

    def test_energy_fallback_reports_uncertainty_and_rejects_silence(self):
        with patch("umamusume_character_build.quality_filter._silero_vad_model", side_effect=RuntimeError("unavailable")):
            intervals, backend, warnings = _speech_intervals(np.zeros(16000, dtype=np.float32), 16000, AudioFilterConfig())
        self.assertEqual(intervals, [])
        self.assertEqual(backend, "amplitude")
        self.assertIn("vad_fallback", warnings[0])

    def test_obvious_defects_skip_pitch_analysis(self):
        with tempfile.TemporaryDirectory() as d, patch("umamusume_character_build.quality_filter._pitch_features") as pitch:
            root = Path(d)
            examples = {
                "silence": (np.zeros(160000), "silent_audio"),
                "nonfinite": (np.full(160000, np.nan), "nonfinite_audio"),
                "quiet": (1e-5*np.sin(np.arange(160000)), "near_silent_audio"),
            }
            clipped = .1*np.sin(np.arange(160000)); clipped[80000:80160] = 1
            examples["clipped"] = clipped, "clipped_audio"
            overshoot = .1*np.sin(np.arange(160000)); overshoot[80000] = 1.1
            examples["overshoot"] = overshoot, "out_of_pcm_range"
            for name, (samples, expected) in examples.items():
                with self.subTest(name=name):
                    path = write_audio(root/f"{name}.wav", data=samples)
                    quality, issue = analyze_audio(str(path))
                    self.assertEqual(issue, expected)
                    self.assertEqual(quality_reason(quality), expected)
            pitch.assert_not_called()


class TextTest(unittest.TestCase):
    def test_normal_japanese_is_not_mistaken_for_acting(self):
        for text in ("トレーナー、今日は予定を確認しましょう。", "あの景色をもう一度見たいと思ったの。",
                     "きょうはいっしょにたくさんはしろうね。", "今日は予定を確認してから走りましょう。"*4):
            self.assertEqual(is_valid_japanese_text(text), (True, "ok"))
            self.assertEqual(_reference_text_style_score(text), 0)
            self.assertEqual(_vocalization_score(text), 0)

    def test_written_laughs_and_standalone_gasps_get_bounded_penalties(self):
        for text in ("いぢっ…熱すぎました…いぢぢっ。", "えっ！？", "そうなんです…あっはっは…。", "えへへ、新しい話です。",
                     "くしゅん！うぅ…風邪かなぁ？", "うおぉぉ！空よ晴れてください。"):
            self.assertLess(_vocalization_score(text), 0)
        self.assertEqual(_vocalization_score("私はご飯派ですっ。"), 0)
        self.assertEqual(_vocalization_score("トレーナーさんに会いたかったです。"), 0)


class SelectionTest(unittest.TestCase):
    def test_character_contract_keeps_existing_shape_and_default_model(self):
        kwargs = dict(character_dir=Path("character"), prompt_text="persona",
                      name_info={"name_en": "Test Uma", "name_zh": "测试", "name_jp": "テスト"},
                      audio_target=Path("character/reference.wav"),
                      text_jp_target=Path("character/reference_jp.txt"), text_zh_target=None,
                      quality=valid_quality(sample_rate=48000))
        data = _build_character_config(**kwargs).model_dump(mode="json")
        self.assertEqual(set(data), {"id", "name_zh", "name_en", "name_jp", "version", "created_at",
                                     "last_updated", "system_prompt", "personality", "voice_config", "metadata"})
        self.assertEqual(data["voice_config"], {
            "model": "IndexTTS2", "ref_audio_path": "reference.wav", "ref_text_path": "reference_jp.txt",
            "no_voice": "false", "language_code": "ja-JP", "sample_rate": 48000,
        })
        override = _build_character_config(**kwargs, tts_model="FishSpeech").model_dump(mode="json")
        self.assertEqual(override["voice_config"], {**data["voice_config"], "model": "FishSpeech"})

    def test_missing_voice_directory_has_report_and_invalid_pin_preserves_existing_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            report = root/"report.json"
            self.assertIsNone(_select_best_audio(root/"missing", report_path=report))
            self.assertEqual(json.loads(report.read_text())["candidate_count"], 0)
            before = report.read_bytes()
            short = write_audio(root/"short.wav", duration=1)
            with self.assertRaises(ValueError):
                _select_best_audio(root, reference_audio=short, report_path=report)
            self.assertEqual(report.read_bytes(), before)

    def test_corrupt_file_and_all_failed_pool_produce_no_reference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"broken.wav").write_bytes(b"not an audio file")
            selected = _select_best_audio(root, report_path=root/"report.json")
            self.assertIsNone(selected)
            report = json.loads((root/"report.json").read_text())
            self.assertEqual(report["status"], "no_eligible_audio")
            self.assertEqual(report["candidates"][0]["rejection_reason"], "analysis_failed")
            self.assertFalse(report["candidates"][0]["eligible"])

    def test_valid_recording_without_transcript_is_ineligible(self):
        with tempfile.TemporaryDirectory() as d:
            path = write_audio(Path(d)/"voice.wav")
            path.with_suffix(".txt").unlink()
            self.assertEqual(_evaluate_candidate(path).audio_issue, "missing_reference_text")

    def test_candidate_limit_does_not_prefer_larger_long_recordings(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            near = write_audio(root/"near.wav", duration=11)
            write_audio(root/"long.wav", duration=25)
            with patch("umamusume_character_build.audio_selection._evaluate_candidate",
                       side_effect=lambda p: AudioSelection(p, quality=valid_quality(), score_components={"score":1})):
                result = _select_best_audio(root, max_candidates=1, report_path=root/"report.json")
            self.assertEqual(result.audio_path, near.resolve())
            report = json.loads((root/"report.json").read_text())
            self.assertEqual(report["analyzed_count"], 1)
            self.assertIn("candidate_limit", [r["rejection_reason"] for r in report["candidates"]])

    def test_ties_use_stable_filenames_and_explicit_reference_overrides_ranking(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first, second = write_audio(root/"a.wav"), write_audio(root/"b.wav")
            with patch("umamusume_character_build.audio_selection._evaluate_candidate",
                       side_effect=lambda p: AudioSelection(p, quality=valid_quality(), score_components={"score":1})):
                self.assertEqual(_select_best_audio(root).audio_path, first.resolve())
                self.assertEqual(_select_best_audio(root, reference_audio=second).audio_path, second.resolve())

    def test_saved_choice_survives_rebuild_and_preserves_the_independent_ranking(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "umamusume_character_build.audio_selection.analyze_audio", return_value=(valid_quality(), None)
        ):
            root = Path(d)
            prompts = root / "prompts"
            prompts.mkdir()
            (prompts / "Example.md").write_text("persona")
            voices = root / "voices"
            role = voices / "Example"
            role.mkdir(parents=True)
            first = write_audio(role / "a.wav", duration=12)
            chosen = write_audio(role / "b.wav", duration=9)
            transcript = chosen.with_suffix(".txt")
            transcript.write_text("明日はみんなで一緒に、新しいコースを走ります。", encoding="utf-8")
            choices_path = root / "voices.selections.json"
            choice = {"path": "Example/b.wav", "audio_sha256": file_digest(chosen),
                      "text_sha256": file_digest(transcript)}
            choices_path.write_text(json.dumps({"example": choice}))
            names = root / "names.json"
            names.write_text("{}")
            args = dict(prompt_dir=prompts, voice_dir=voices, image_dir=root / "images",
                        output_dir=root / "cards", character_map_path=names,
                        ranking_options=RankingOptions(mode="rules"))
            card = root / "cards" / "example"
            report_path = card / "audio_selection.json"

            self.assertEqual(build_characters(**args), ["example"])
            report = json.loads(report_path.read_text())
            self.assertEqual(report["selected_source"], str(chosen.resolve()))
            self.assertEqual(report["top5"][0]["source"], str(first.resolve()))
            self.assertEqual((report["selection_mode"], report["selected_rank"]), ("curated", 2))
            self.assertEqual((card / "reference_jp.txt").read_bytes(), transcript.read_bytes())

            build_characters(**args, max_candidates=1)
            limited = json.loads(report_path.read_text())
            self.assertEqual(limited["analyzed_count"], 1)
            self.assertEqual(limited["selected_source"], str(chosen.resolve()))
            before = {p.name: p.read_bytes() for p in card.iterdir()}
            for change in ({"audio_sha256": "0" * 64}, {"text_sha256": "0" * 64},
                           {"path": "Other/b.wav"}):
                with self.subTest(change=change):
                    choices_path.write_text(json.dumps({"example": {**choice, **change}}))
                    with self.assertRaises(ValueError):
                        build_characters(**args)
                    self.assertEqual({p.name: p.read_bytes() for p in card.iterdir()}, before)

            build_characters(**args, target_characters=["Example"], reference_audio=first)
            explicit = json.loads(report_path.read_text())
            self.assertEqual(explicit["selection_mode"], "manual")
            self.assertEqual(explicit["selected_source"], str(first.resolve()))
            self.assertEqual((card / "reference_jp.txt").read_bytes(), first.with_suffix(".txt").read_bytes())

    def test_edge_export_preserves_waveform_channels_rate_and_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = write_audio(root/"source.wav", rate=48000,
                                 data=np.column_stack((np.linspace(-.4,.4,48000), np.linspace(.3,-.3,48000))))
            q = valid_quality(sample_rate=48000, trim_start_sample=1000, trim_end_sample=45000)
            result = export_reference(AudioSelection(source, source.with_suffix('.txt'), quality=q), root/"out")
            out, rate = sf.read(result[0], always_2d=True)
            original, _ = sf.read(source, always_2d=True)
            self.assertEqual(rate, 48000)
            np.testing.assert_allclose(out, original[1000:45000], atol=2e-7)
            self.assertEqual(result[1].read_bytes(), source.with_suffix('.txt').read_bytes())

    def test_manual_existing_reference_is_staged_before_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)/"character"; directory.mkdir()
            path = write_audio(directory/"reference.wav", duration=1)
            jp = directory/"reference_jp.txt"; jp.write_text("既存の台詞です。", encoding="utf-8")
            selection = AudioSelection(path, jp, quality=valid_quality(trim_start_sample=160, trim_end_sample=15840))
            audio, text, _ = _copy_audio(selection, directory)
            self.assertEqual(sf.info(audio).frames, 15680)
            self.assertEqual(text.read_text(), "既存の台詞です。")

    def test_no_eligible_audio_builds_no_voice_and_dry_run_does_not_write(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompt=root/"prompts"; prompt.mkdir(); (prompt/"Test_Uma.md").write_text("persona")
            voices=root/"voices"/"Test Uma"; voices.mkdir(parents=True)
            write_audio(voices/"short.wav", duration=1)
            mapping=root/"names.json"; mapping.write_text('{}')
            kwargs=dict(prompt_dir=prompt, voice_dir=root/"voices", image_dir=root/"images",
                        output_dir=root/"out", character_map_path=mapping, audio_review_dir=root/"review")
            build_characters(**kwargs, dry_run=True)
            self.assertFalse((root/"out").exists())
            self.assertFalse((root/"review").exists())
            build_characters(**kwargs)
            cfg=json.loads((root/"out"/"test_uma"/"config.json").read_text())
            self.assertEqual(cfg["voice_config"]["no_voice"], "true")
            self.assertEqual(cfg["voice_config"]["model"], "IndexTTS2")
            self.assertIsNone(cfg["voice_config"]["ref_audio_path"])
            self.assertTrue((root/"out"/"test_uma"/"audio_selection.json").exists())


if __name__ == "__main__":
    unittest.main()
