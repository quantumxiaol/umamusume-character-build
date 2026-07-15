from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umamusume_character_build.character_builder import package_character_images


class PackageCharacterImagesTest(unittest.TestCase):
    def test_packages_all_jsf_variants_and_keeps_01_as_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "result-images" / "Admire Vega"
            character_dir = root / "characters" / "admire_vega"
            source_dir.mkdir(parents=True)
            character_dir.mkdir(parents=True)

            (source_dir / "Jsf_103302.png").write_bytes(b"variant-02")
            (source_dir / "Jsf_103301.png").write_bytes(b"variant-01")
            (source_dir / "Jsf_103303.webp").write_bytes(b"variant-03")
            (source_dir / "Zf_103301.png").write_bytes(b"zf")
            (character_dir / "JSF_4_Admire-Vega.png").write_bytes(b"stale")

            copied = package_character_images(
                "Admire Vega",
                character_dir,
                {"admire vega": source_dir},
            )

            self.assertEqual(
                {path.name for path in copied},
                {
                    "JSF_Admire-Vega.png",
                    "JSF_2_Admire-Vega.png",
                    "JSF_3_Admire-Vega.webp",
                    "ZF_Admire-Vega.png",
                },
            )
            self.assertEqual((character_dir / "JSF_Admire-Vega.png").read_bytes(), b"variant-01")
            self.assertEqual((character_dir / "JSF_2_Admire-Vega.png").read_bytes(), b"variant-02")
            self.assertEqual((character_dir / "JSF_3_Admire-Vega.webp").read_bytes(), b"variant-03")
            self.assertFalse((character_dir / "JSF_4_Admire-Vega.png").exists())


if __name__ == "__main__":
    unittest.main()
