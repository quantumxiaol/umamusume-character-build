from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umamusume_character_build.character_builder import _load_character_map, _resolve_name_info


class CharacterNameMappingTest(unittest.TestCase):
    def test_loads_legacy_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            map_path = Path(temp_dir) / "characters.json"
            map_path.write_text(
                json.dumps({"爱慕织姬": "Admire Vega"}, ensure_ascii=False),
                encoding="utf-8",
            )

            records = _load_character_map(map_path)
            resolved = _resolve_name_info("Admire Vega", records, "prompt without a title")

            self.assertEqual(resolved["name_zh"], "爱慕织姬")
            self.assertEqual(resolved["name_en"], "Admire Vega")

    def test_loads_schema_v2_and_applies_overrides_without_slug_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            map_path = root / "umamusume_characters.json"
            overrides_path = root / "character_name_overrides.json"
            map_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "characters": [
                            {
                                "name_cn": "旧中文名",
                                "name_en": "Curren Bouquetd'or",
                                "name_ja": "カレンブーケドール",
                                "wiki_title": "机伶金花",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            overrides_path.write_text(
                json.dumps({"机伶金花": "Curren Bouquetd'or"}, ensure_ascii=False),
                encoding="utf-8",
            )

            records = _load_character_map(map_path, overrides_path)
            resolved = _resolve_name_info("Curren Bouquetdor", records, "prompt without a title")

            self.assertEqual(resolved["name_zh"], "机伶金花")
            self.assertEqual(resolved["name_en"], "Curren Bouquetdor")
            self.assertEqual(resolved["name_jp"], "カレンブーケドール")
            self.assertEqual(
                resolved["source_wiki"],
                "https://wiki.biligame.com/umamusume/机伶金花",
            )

    def test_resolves_unindexed_role_from_its_own_identity_field(self) -> None:
        for english, chinese, field, expected in (
            ("Casino Drive", "娱乐场", "- **姓名与身份**：娱乐场（カジノドライヴ）", "カジノドライヴ"),
            ("Hoshina Kiyoko", "保科健子", "- **姓名与职衔**：保科健子（保科健子／ほしな きよこ）", "保科健子"),
            ("Hayakawa Tazuna", "骏川手纲", "扮演主体是特雷森学园的骏川手纲（駿川たづな）。", "駿川たづな"),
            ("Kashimoto Riko", "樫本理子", "- **姓名与职衔**：樫本理子（代理理事长）", "Kashimoto Riko"),
        ):
            with self.subTest(english=english):
                prompt = f"# 角色扮演提示词：{chinese}（{english}）\n- 室友：小栗帽（オグリキャップ）\n{field}"
                self.assertEqual(_resolve_name_info(english, {}, prompt)["name_jp"], expected)


if __name__ == "__main__":
    unittest.main()
