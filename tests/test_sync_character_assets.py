import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from scripts.sync_character_assets import add_missing_prompts


class NewPromptImportTest(unittest.TestCase):
    def test_imports_only_missing_role_texts_and_keeps_existing_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crawler = root / "crawler"
            prompts = root / "result-prompts"
            prompts.mkdir()
            existing = prompts / "Still in Love.txt"
            existing.write_text("agent prompt", encoding="utf-8")
            for role in ("Still_in_Love", "Hoshina_Kiyoko", "_notes", ".draft"):
                folder = crawler / role
                folder.mkdir(parents=True)
                (folder / f"{role}.md").write_text(f"# {role}\n", encoding="utf-8")
            partial = crawler / "Partial"
            partial.mkdir()
            (partial / "sources.md").write_text("notes", encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                add_missing_prompts(crawler, prompts, apply=False)
                self.assertEqual(list(prompts.iterdir()), [existing])
                add_missing_prompts(crawler, prompts, apply=True)
                # A later crawler change must not replace the previously imported input.
                (crawler / "Hoshina_Kiyoko/Hoshina_Kiyoko.md").write_text("upstream revision")
                add_missing_prompts(crawler, prompts, apply=True)

            self.assertEqual({p.name for p in prompts.iterdir()}, {existing.name, "Hoshina_Kiyoko.md"})
            self.assertEqual(existing.read_text(), "agent prompt")
            self.assertEqual((prompts / "Hoshina_Kiyoko.md").read_text(), "# Hoshina_Kiyoko\n")
