"""Check complete candidate datasets and the human review gate."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.criteria_schema import load_catalogue
from src.data.check_extraction_dataset import (
    FULL, QUOTAS, inspect_dialogues, prepare_samples, read_jsonl, review_progress, verify_frozen_files,
)


def small_dialogue(identifier, family, split, position="CB"):
    return {"id": identifier, "family_id": family, "split": split,
            "source": {"kind": "synthetic", "review_status": "pending"},
            "turns": [{"user": f"Recherche {identifier} au poste {position}",
                       "target": {"intent": "recommend", "filters": {"position": position}}}]}


class TestExtractionDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = load_catalogue()
        cls.partitions = {split: read_jsonl(FULL / f"{split}.jsonl") for split in QUOTAS}
        cls.records, cls.counts, cls.errors = inspect_dialogues(cls.partitions, cls.catalogue)

    def test_complete_quotas_and_automatic_checks(self):
        self.assertEqual(self.counts, QUOTAS)
        self.assertEqual(self.errors, [])
        self.assertEqual(len(self.records), 2540)
        test = self.partitions["test"]
        human = sum(len(row["turns"]) for row in test if row["source"]["kind"] == "manual")
        self.assertEqual(human, 40)
        self.assertEqual(sum(len(row["turns"]) for row in test), 300)
        self.assertEqual(test, read_jsonl(FULL / "test_human.jsonl") + read_jsonl(FULL / "test_synthetic.jsonl"))

    def test_family_and_context_leakage_are_rejected(self):
        train = small_dialogue("a", "shared", "train")
        validation = small_dialogue("b", "shared", "validation")
        validation["turns"][0]["user"] = train["turns"][0]["user"]
        _, _, errors = inspect_dialogues({"train": [train], "validation": [validation]}, self.catalogue)
        messages = {error["error"] for error in errors}
        self.assertIn("family crosses partitions", messages)
        self.assertIn("identical context crosses partitions", messages)

    def test_unknown_fields_and_impossible_age_merges_are_rejected(self):
        row = small_dialogue("invalid", "train-invalid", "train")
        row["turns"][0]["target"]["filters"]["nationality"] = "France"
        _, _, errors = inspect_dialogues({"train": [row]}, self.catalogue)
        self.assertTrue(any("nationality" in error["error"] for error in errors))
        row = small_dialogue("age", "train-age", "train")
        row["turns"][0]["target"]["filters"].update({"min_age": 25, "max_age": 30})
        row["turns"].append({"user": "Finalement 22 ans maximum", "target": {"intent": "refine", "filters": {"max_age": 22}}})
        _, _, errors = inspect_dialogues({"train": [row]}, self.catalogue)
        self.assertTrue(any("min_age must not exceed max_age" in error["error"] for error in errors))
        row = small_dialogue("deletion", "train-deletion", "train")
        row["turns"].append({"user": "Supprime la limite de budget", "target": {"intent": "refine", "filters": {"max_budget_eur": None}}})
        _, _, errors = inspect_dialogues({"train": [row]}, self.catalogue)
        self.assertTrue(any("deletion of absent criterion" in error["error"] for error in errors))

    def test_zero_candidate_budget_does_not_make_structure_invalid(self):
        row = small_dialogue("no-result", "train-no-result", "train")
        row["turns"][0]["target"]["filters"]["max_budget_eur"] = 0
        records, _, errors = inspect_dialogues({"train": [row]}, self.catalogue)
        self.assertEqual(records[0]["outcome"], "passed")
        self.assertTrue(all(error["error"] == "intent quotas differ" for error in errors))

    def test_samples_are_reproducible_and_include_flagged_cases(self):
        selected, counts = prepare_samples(self.records)
        second, second_counts = prepare_samples(self.records)
        self.assertEqual(selected, second)
        self.assertEqual(counts, second_counts)
        self.assertEqual(counts, {"train": 200, "validation": 48, "test_synthetic": 55})
        selected_ids = {row["id"] for row in selected}
        for record in self.records:
            if record["flags"] and not record["previously_reviewed"]:
                self.assertIn(record["id"], selected_ids)

    def test_review_gate_requires_real_versioned_decisions(self):
        selected, _ = prepare_samples(self.records)
        hashes = {split: split + "-checksum" for split in QUOTAS}
        progress = review_progress(selected, [], hashes)
        self.assertTrue(progress["pending_ids"])
        first = next(row for row in selected if not row["previously_reviewed"])
        decision = {"id": first["id"], "decision": "approved", "reviewed_by": "Anaëlle",
                    "date": "2026-12-15", "dataset_sha256": hashes[first["split"]]}
        progress = review_progress(selected, [decision], hashes)
        self.assertEqual(progress["approved_count"], 1)
        self.assertNotIn(first["id"], progress["pending_ids"])
        progress = review_progress(selected, [dict(decision, reviewed_by="Anaëlle Pollart")], hashes)
        self.assertEqual(progress["approved_count"], 1)
        with self.assertRaises(ValueError):
            review_progress(selected, [dict(decision, reviewed_by="assistant")], hashes)
        with self.assertRaises(ValueError):
            review_progress(selected, [dict(decision, dataset_sha256="old")], hashes)

    def test_synthetic_test_wording_changes_are_documented(self):
        raw = read_jsonl(FULL.parent / "incoming/test_synthetic_received.jsonl")
        annotated = read_jsonl(FULL / "test_synthetic.jsonl")
        corrections = read_jsonl(FULL / "test_corrections.jsonl")
        self.assertEqual(len(raw), len(annotated))
        for before, after in zip(raw, annotated):
            self.assertEqual(before["id"], after["id"])
            for index, (old, new) in enumerate(zip(before["turns"], after["turns"]), 1):
                if old["user"] != new["user"]:
                    identifier = f"{after['id']}:{index}"
                    self.assertTrue(any(change.get("id") == identifier and change.get("before") == old["user"] and change.get("after") == new["user"] for change in corrections))
            self.assertEqual(before["family_id"], after["family_id"])
        santos = next(row for row in annotated if row["id"] == "test-synthetic-100")
        self.assertEqual(santos["turns"][0]["target"]["players"], [{"name": "Walker"}])
        self.assertEqual(santos["turns"][1]["target"]["players"][0]["name"], "Kyle Walker")

    def test_freeze_detects_changed_data_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_bytes(b"original")
            manifest = {"files_sha256": {"train.jsonl": hashlib.sha256(path.read_bytes()).hexdigest()}}
            verify_frozen_files(manifest, Path(directory))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_frozen_files(manifest, Path(directory))
            self.assertEqual(path.read_bytes(), b"changed")

    def test_final_manifest_matches_approved_dataset(self):
        manifest = json.loads((FULL / "dataset_manifest.json").read_text(encoding="utf-8"))
        verify_frozen_files(manifest)
        self.assertEqual(manifest["status"], "frozen")
        self.assertEqual(manifest["approval"]["approved_by"], "Anaëlle Pollart")
        self.assertEqual(manifest["target_counts"], {"train": 2000, "validation": 240, "test": 300})
        self.assertEqual(manifest["human_test_targets"], 40)
        self.assertEqual(manifest["synthetic_test_targets"], 260)


if __name__ == "__main__":
    unittest.main()
