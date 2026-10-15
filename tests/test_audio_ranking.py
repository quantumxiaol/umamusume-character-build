from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_audio_selection import valid_quality, write_audio
from umamusume_character_build.audio_selection import AudioSelection, _evaluate_candidate, _select_best_audio
from umamusume_character_build.audio_ranking import (
    RankingOptions, distinct_candidates, peer_medians, rank_candidates, relative_scores,
)
from umamusume_character_build.voice_sources import character_voice_dirs
from umamusume_character_build.character_builder import build_characters


def candidate(root, index, *, style=0, duration_tier=0, score=1):
    path = write_audio(root/f"voice_{index}.wav", duration=10+index*.01)
    text = path.with_suffix(".txt")
    text.write_text(f"今日の予定を確認します。番号{index}について相談しましょう。", encoding="utf-8")
    return AudioSelection(path, text, quality=valid_quality(), reference_text=text.read_text(),
                          score_components={"rule":score}, style_tier=style, duration_tier=duration_tier)


class RankingTest(unittest.TestCase):
    def test_medoid_excludes_self_and_does_not_favor_isolated_outlier(self):
        vectors=np.array([[1,0], [.99,.1], [.99,-.1], [0,1]])
        scores=peer_medians(vectors, [0,1,2,3])
        self.assertEqual(scores[0][1],3)
        self.assertGreater(scores[0][0],scores[3][0])
        self.assertLess(scores[0][0],1)
        self.assertEqual(peer_medians(vectors[:2],[0,1]), [(None,1),(None,1)])
        with self.assertRaises(ValueError):
            peer_medians(np.zeros((3,2)),[0,1,2])

    def test_duplicate_audio_or_transcript_has_only_one_vote(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            items=[candidate(root,i) for i in range(4)]
            items[1].audio_path.write_bytes(items[0].audio_path.read_bytes())
            items[3]=replace(items[3],reference_text=items[2].reference_text)
            unique,duplicates=distinct_candidates(items)
            self.assertEqual(len(unique),2)
            self.assertEqual(len(duplicates),2)
            self.assertTrue(all(item.duplicate_of for item in duplicates))

    def test_style_and_length_tiers_survive_speaker_reranking(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            items=[candidate(root,i) for i in range(5)]
            items[3]=replace(items[3],style_tier=1)
            items[4]=replace(items[4],duration_tier=1)
            vectors=np.array([[1,0],[.9,.1],[.8,.2],[1,0],[1,0]])
            with patch('umamusume_character_build.audio_ranking.embed_candidates',
                       return_value=(vectors,[False]*5,{})):
                ranked,_,info=rank_candidates(items,RankingOptions())
            self.assertEqual(info['used'],'roletone')
            self.assertEqual([item.style_tier for item in ranked],[0,0,0,0,1])
            self.assertEqual([item.duration_tier for item in ranked[:4]],[0,0,0,1])
            self.assertEqual(info['peer_pool_size'],4)

    def test_failed_model_rolls_back_whole_character_to_rules(self):
        with tempfile.TemporaryDirectory() as d:
            items=[candidate(Path(d),i,score=i) for i in range(5)]
            with patch('umamusume_character_build.audio_ranking.embed_candidates', side_effect=RuntimeError('offline')):
                ranked,_,info=rank_candidates(items,RankingOptions())
            self.assertEqual(info['status'],'rules_fallback')
            self.assertEqual([x.score for x in ranked],[4,3,2,1,0])
            self.assertTrue(all(x.representativeness is None for x in ranked))

    def test_too_few_normal_peers_never_uses_expressive_voices_as_anchors(self):
        with tempfile.TemporaryDirectory() as d:
            items=[candidate(Path(d),i,style=int(i>=2)) for i in range(5)]
            with patch('umamusume_character_build.audio_ranking.embed_candidates') as embed:
                _,_,info=rank_candidates(items,RankingOptions())
            embed.assert_not_called()
            self.assertEqual(info['status'],'insufficient_ordinary_peers')

    def test_relative_statistics_do_not_reward_flat_pitch(self):
        with tempfile.TemporaryDirectory() as d:
            items=[replace(candidate(Path(d),i),quality=valid_quality(pitch_range_semitones=value))
                   for i,value in enumerate([10,10,11,12,60])]
            scored=relative_scores(items)
            self.assertEqual(scored[0].score,scored[3].score)
            self.assertLess(scored[-1].score,scored[0].score)

    def test_quality_cache_reuses_audio_but_rechecks_changed_text(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); item=candidate(root,0); cache=root/'cache'
            with patch('umamusume_character_build.audio_selection.analyze_audio',return_value=(valid_quality(),None)) as analyze:
                first=_evaluate_candidate(item.audio_path,cache)
                item.text_jp.write_text('ふあぁ…昨日は夜更かししてしまいました。',encoding='utf-8')
                second=_evaluate_candidate(item.audio_path,cache)
                self.assertEqual(analyze.call_count,1)
                self.assertFalse(first.quality_cache_hit)
                self.assertTrue(second.quality_cache_hit)
                self.assertEqual(second.style_tier,1)
                item.audio_path.write_bytes(item.audio_path.read_bytes()+b'changed')
                _evaluate_candidate(item.audio_path,cache)
                self.assertEqual(analyze.call_count,2)

    def test_top5_report_and_paths_follow_final_ranking(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); inputs=root/'input';inputs.mkdir()
            items=[candidate(inputs,i,score=i) for i in range(7)]
            by_path={item.audio_path.resolve():replace(item,audio_path=item.audio_path.resolve()) for item in items}
            report=root/'out/audio_selection.json'
            with patch('umamusume_character_build.audio_selection._evaluate_candidate',side_effect=by_path.__getitem__):
                winner=_select_best_audio(inputs,report_path=report,ranking_options=RankingOptions(mode='rules'))
            data=json.loads(report.read_text())
            self.assertEqual(winner.audio_path,items[-1].audio_path.resolve())
            self.assertEqual(len(data['top5']),5)
            self.assertEqual(data['top5'][0]['source'],str(winner.audio_path))
            self.assertTrue(report.with_name('audio_top5.csv').is_file())

    def test_7_second_fallback_is_eligible_but_short_gasps_are_not(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); item=candidate(root,0)
            with patch('umamusume_character_build.audio_selection.analyze_audio',
                       return_value=(valid_quality(duration=7,effective_duration=6),None)):
                result=_evaluate_candidate(item.audio_path)
            self.assertIsNone(result.audio_issue)
            self.assertEqual(result.duration_tier,1)
            with patch('umamusume_character_build.audio_selection.analyze_audio',
                       return_value=(valid_quality(duration=10,effective_duration=5),None)):
                self.assertEqual(_evaluate_candidate(item.audio_path).audio_issue,'insufficient_speech')


class SourceTest(unittest.TestCase):
    def test_id_and_exact_name_mapping_do_not_mix_characters(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ['1003-トウカイテイオー','11003-別人','Tokai Teio','Tokai Teio Extra']:
                (root/name).mkdir()
            matches=character_voice_dirs(root,names=['Tokai Teio','トウカイテイオー'],character_id='1003')
            self.assertEqual({p.name for p in matches},{'1003-トウカイテイオー','Tokai Teio'})

    def test_external_recursive_audio_build_preserves_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            prompts=root/'prompts';prompts.mkdir();(prompts/'Tokai_Teio.md').write_text('persona')
            mapping=root/'map.json';mapping.write_text(json.dumps({'characters':[{
                'id':'1003','name_en':'Tokai Teio','name_cn':'东海帝王','name_ja':'トウカイテイオー'}]}))
            external=root/'external';story=external/'1003-トウカイテイオー'/'story';story.mkdir(parents=True)
            item=candidate(story,0)
            with patch('umamusume_character_build.audio_selection._evaluate_candidate',return_value=item):
                build_characters(prompts,root/'missing',root/'images',root/'build',mapping,
                                 extra_voice_dirs=(external,),ranking_options=RankingOptions(mode='rules'))
            cfg=json.loads((root/'build/tokai_teio/config.json').read_text())
            self.assertEqual(cfg['voice_config']['no_voice'],'false')
            self.assertEqual(cfg['voice_config']['model'],'IndexTTS2')
            self.assertEqual(cfg['voice_config']['ref_audio_path'],'reference.wav')
            self.assertNotIn('ranking',cfg)


if __name__ == '__main__':
    unittest.main()
