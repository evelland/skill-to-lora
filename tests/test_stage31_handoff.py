"""Pure-stdlib tests for Stage 3.1 source handoff and checked-data intake."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from skill2lora.platform.stage31_intake import IntakeError, audit

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "import_stage31.py"
spec = importlib.util.spec_from_file_location("stage31_import_tool", SCRIPT)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class SourceImportTests(unittest.TestCase):
    def test_directory_scan_imports_only_allowlist(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as output_dir:
            source, dest = Path(source_dir), Path(output_dir)
            (source / "skill2lora").mkdir()
            (source / "skill2lora/stage31.py").write_text("value = 1\n")
            (source / "skill2lora/core.py").write_text("DANGEROUS = True\n")
            (source / "runs").mkdir()
            (source / "runs/checked.jsonl").write_text("{}\n")
            planned = tool.plan(source, dest)
            self.assertEqual([r["path"] for r in planned], ["skill2lora/stage31.py"])
            self.assertEqual(planned[0]["action"], "add")
            self.assertFalse((dest / "skill2lora/stage31.py").exists())
            tool.import_files(source, dest)
            self.assertEqual((dest / "skill2lora/stage31.py").read_text(), "value = 1\n")
            self.assertFalse((dest / "skill2lora/core.py").exists())
            self.assertEqual(tool.plan(source, dest)[0]["action"], "same")

    def test_archive_does_not_extract_outside_repository_or_overwrite_silently(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = root / "stage31.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("src/skill2lora/stage31_data.py", "good = True\n")
                z.writestr("../../evil.py", "bad = True")
                z.writestr("src/skill2lora/core.py", "DANGEROUS = True")
            destination = root / "checkout"
            destination.mkdir()
            rows = tool.import_files(archive, destination)
            self.assertEqual(len(rows), 1)
            self.assertTrue((destination / "skill2lora/stage31_data.py").exists())
            self.assertFalse((root / "evil.py").exists())
            self.assertFalse((destination / "skill2lora/core.py").exists())
            (destination / "skill2lora/stage31_data.py").write_text("modified locally\n")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                tool.import_files(archive, destination)
            self.assertEqual((destination / "skill2lora/stage31_data.py").read_text(),
                             "modified locally\n")
            tool.import_files(archive, destination, replace=True)
            self.assertEqual((destination / "skill2lora/stage31_data.py").read_text(),
                             "good = True\n")

    def test_stage22_data_dependency_is_imported(self):
        # data22 imports .generalization; omitting it breaks test_stage22 and test_stage23.
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as dest_dir:
            source, dest = Path(source_dir), Path(dest_dir)
            (source / "skill2lora").mkdir()
            (source / "skill2lora/data22.py").write_text(
                "from .generalization import state_from_mask, state_mask\n"
            )
            (source / "skill2lora/generalization.py").write_text(
                "state_from_mask = lambda x: x\nstate_mask = lambda x: x\n"
            )
            listed = {r["path"] for r in tool.plan(source, dest)}
            self.assertEqual(listed, {
                "skill2lora/data22.py", "skill2lora/generalization.py"
            })
            tool.import_files(source, dest)
            self.assertTrue((dest / "skill2lora/generalization.py").is_file())

    def test_release_runbook_fixture_is_imported(self):
        # Stage 2.1/2.2/2.3 research tests and data22 require this exact skill.
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as dest_dir:
            source, dest = Path(source_dir), Path(dest_dir)
            fixture = source / "skills/release-runbook/SKILL.md"
            fixture.parent.mkdir(parents=True)
            fixture.write_text("# Release runbook\nOriginal fixture content.\n")
            short = source / "skills/release-runbook/SHORT.md"
            short.write_text("# Short prompt\nOriginal short prompt.\n")
            # Do not broaden imports to arbitrary files or untrusted fixture directories.
            other = source / "skills/other/SKILL.md"
            other.parent.mkdir(parents=True)
            other.write_text("Not part of research inputs\n")
            planned = [row["path"] for row in tool.plan(source, dest)]
            self.assertEqual(planned, ["skills/release-runbook/SHORT.md",
                                       "skills/release-runbook/SKILL.md"])
            tool.import_files(source, dest)
            self.assertEqual((dest / "skills/release-runbook/SKILL.md").read_bytes(),
                             fixture.read_bytes())
            self.assertEqual((dest / "skills/release-runbook/SHORT.md").read_bytes(),
                             short.read_bytes())
            self.assertFalse((dest / "skills/other/SKILL.md").exists())

    def test_ambiguous_duplicate_archive_entries_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "dupe.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("one/skill2lora/stage31.py", "first")
                z.writestr("two/skill2lora/stage31.py", "second")
            with self.assertRaisesRegex(ValueError, "distinct"):
                tool.candidate_files(archive)


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.plan_path = self.folder / "plan.json"
        content = {"plan_version": 1, "skill_sha256": "s" * 64,
                   "rules": [{"id": "R1", "requirement": "Return JSON"}]}
        self.plan_path.write_text(json.dumps(content, sort_keys=True, indent=2) + "\n")
        self.plan_hash = hashlib.sha256(self.plan_path.read_bytes()).hexdigest()
        self.data_path = self.folder / "checked.jsonl"

    def row(self, name="c1", tag="", passed=True):
        return {"id": name, "prompt": "example", "response": '{"ok":true}',
                "plan_sha256": self.plan_hash, "skill_sha256": "s" * 64,
                "rule_ids": ["R1"], "bucket": "counterfactual" if tag else "normal",
                "origin_group": "group-"+name, "pair_tag": tag,
                "verifier": {"passed": passed}}

    def save(self, *rows):
        self.data_path.write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_real_schema_provenance_accepted_without_promoting_to_gold(self):
        self.save(self.row("c1", "pairA"), self.row("c2", "pairA", False))
        report = audit(self.data_path, self.plan_path)
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["counterfactual_pairs"], 1)
        self.assertEqual(report["statuses"]["machine_checked"], 1)
        self.assertEqual(report["statuses"]["failed_or_unverified"], 1)
        self.assertEqual(report["warnings"], [])
        self.assertIn("not human approval", report["note"])

    def test_invalid_reference_and_hash_rejected(self):
        invalid = self.row()
        invalid["rule_ids"] = ["R99"]
        self.save(invalid)
        with self.assertRaisesRegex(IntakeError, "unknown plan rule"):
            audit(self.data_path, self.plan_path)
        invalid["rule_ids"] = ["R1"]
        invalid["plan_sha256"] = "wrong"
        self.save(invalid)
        with self.assertRaisesRegex(IntakeError, "plan SHA"):
            audit(self.data_path, self.plan_path)

    def test_duplicate_ids_and_false_human_approval_rejected(self):
        row = self.row()
        self.save(row, row)
        with self.assertRaisesRegex(IntakeError, "Duplicate"):
            audit(self.data_path, self.plan_path)
        row["verifier"] = {"passed": False}
        row["human_review"] = {"approved": True, "note": "mistaken"}
        self.save(row)
        with self.assertRaisesRegex(IntakeError, "cannot approve"):
            audit(self.data_path, self.plan_path)

    def test_incomplete_pair_warns_not_forges_a_pass(self):
        self.save(self.row("c1", "pairA"))
        report = audit(self.data_path, self.plan_path)
        self.assertEqual(len(report["warnings"]), 1)
        self.assertEqual(report["statuses"]["machine_checked"], 1)


if __name__ == "__main__":
    unittest.main()
