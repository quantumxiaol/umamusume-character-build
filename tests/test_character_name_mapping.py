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


if __name__ == "__main__":
    unittest.main()
