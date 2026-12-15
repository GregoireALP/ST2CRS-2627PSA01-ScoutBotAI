"""Check the pending dialogues without exporting them for training."""

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path

from pydantic import ValidationError

from src.criteria_schema import (
    ClarificationNeeded, CriteriaRequest, load_catalogue, update_search, validate_catalogue,
)
from src.extraction_pilot import dialogue_examples, read_dialogues


ROOT = Path(__file__).resolve().parents[1] / "data/training/extraction"
INCOMING = ROOT / "incoming"


def read_rows(name):
    return [json.loads(line) for line in (INCOMING / name).read_text(encoding="utf-8").splitlines()]


class TestExtractionIntake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = read_rows("train_extra_candidates.jsonl")
        cls.test = read_rows("test_candidates.jsonl")
        cls.catalogue = load_catalogue()

    def test_counts_provenance_and_reserved_splits(self):
        self.assertEqual((len(self.training), sum(len(r["turns"]) for r in self.training)), (12, 18))
        self.assertEqual((len(self.test), sum(len(r["turns"]) for r in self.test)), (54, 65))
        ids = [r["id"] for r in self.training + self.test]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse({r["family_id"] for r in self.training} & {r["family_id"] for r in self.test})
        for row in self.training + self.test:
            self.assertEqual(row["source"]["review_status"], "pending")
        for row in self.test:
            self.assertEqual(row["split"], "test")
            self.assertTrue(row["source"]["human_origin_confirmed"])
            self.assertTrue(row["source"]["independence_confirmed"])
            self.assertFalse(row["source"]["ai_wording_assistance"])

    def test_proposed_json_and_preserved_text(self):
        valid = 0
        unresolved = 0
        for row in self.training + self.test:
            for turn in row["turns"]:
                with self.subTest(dialogue=row["id"], message=turn["user"]):
                    digest = hashlib.sha256(turn["user"].encode("utf-8")).hexdigest()
                    self.assertEqual(digest, turn["original_user_sha256"])
                    if turn["target"] is None:
                        unresolved += 1
                        self.assertNotEqual(turn["assessment"]["category"], "core")
                    else:
                        CriteriaRequest.model_validate(turn["target"])
                        valid += 1
        self.assertEqual((valid, unresolved), (79, 4))

    def test_training_annotations_and_clarifications(self):
        examples = [p for row in self.training for p in dialogue_examples(row, self.catalogue)]
        self.assertEqual(len(examples), 18)
        self.assertEqual(self.training[0]["turns"][0]["target"]["filters"]["max_budget_eur"], 17999999)
        self.assertEqual(self.training[4]["turns"][0]["target"]["filters"]["max_budget_eur"], 44999999)

    def test_recorded_catalogue_and_dialogue_checks(self):
        for row in self.training + self.test:
            active = None
            for index, turn in enumerate(row["turns"], 1):
                if turn["target"] is None:
                    continue
                with self.subTest(dialogue=row["id"], turn=index):
                    request = CriteriaRequest.model_validate(turn["target"])
                    try:
                        candidate = update_search(active, request)
                        checked = candidate if request.intent == "refine" else request
                        _, player_ids = validate_catalogue(checked, self.catalogue)
                    except ClarificationNeeded as error:
                        self.assertEqual(turn["checks"]["catalogue"], "clarification")
                        self.assertEqual(turn["checks"]["clarify_field"], error.field)
                    else:
                        active = candidate
                        self.assertEqual(turn["checks"]["catalogue"], "passed")
                        self.assertEqual(turn["checks"]["resolved_player_ids"], player_ids)

    def test_contradiction_and_explicit_repair(self):
        turns = self.training[9]["turns"]
        active = CriteriaRequest.model_validate(turns[0]["target"])
        change = dict(turns[1]["target"])
        change.pop("clarify")
        with self.assertRaises(ValidationError):
            update_search(active, CriteriaRequest.model_validate(change))
        with self.assertRaises(ClarificationNeeded):
            update_search(active, CriteriaRequest.model_validate(turns[1]["target"]))
        repaired = update_search(active, CriteriaRequest.model_validate(turns[2]["target"]))
        self.assertEqual(active.filters.min_age, 29)
        self.assertIsNone(repaired.filters.min_age)
        self.assertEqual(repaired.filters.max_age, 26)

    def test_catalogue_ambiguity_and_test_complement(self):
        row = next(r for r in self.test if r["id"] == "test-s3-11")
        with self.assertRaises(ClarificationNeeded) as error:
            validate_catalogue(CriteriaRequest.model_validate(row["turns"][0]["target"]), self.catalogue)
        self.assertEqual(error.exception.field, "players")
        manifest = json.loads((ROOT / "full/dataset_manifest.json").read_text(encoding="utf-8"))
        counts = {}
        for row in self.test:
            for turn in row["turns"]:
                if turn["assessment"]["category"] == "core":
                    intent = turn["target"]["intent"]
                    counts[intent] = counts.get(intent, 0) + 1
        human_counts = {}
        for row in read_rows("../full/test_human.jsonl"):
            for turn in row["turns"]:
                intent = turn["target"]["intent"]
                human_counts[intent] = human_counts.get(intent, 0) + 1
        self.assertEqual(counts, human_counts)
        self.assertEqual(sum(counts.values()), 40)
        self.assertEqual(manifest["synthetic_test_targets"], 260)
        for split in ("train", "validation"):
            report = json.loads((ROOT / f"full/{split}_generation.json").read_text(encoding="utf-8"))
            for name, digest in report["input_sha256"].items():
                self.assertEqual(hashlib.sha256((ROOT.parents[2] / name).read_bytes()).hexdigest(), digest)

    def test_test_candidates_are_rejected_by_pilot_reader(self):
        with self.assertRaises(ValueError):
            read_dialogues([INCOMING / "test_candidates.jsonl"])

    def test_validation_candidates_are_not_automatically_released(self):
        rows = read_rows("validation_candidates.jsonl")
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(len(row["turns"]) for row in rows), 10)
        valid = 0
        for row in rows:
            self.assertEqual(row["split"], "validation")
            self.assertEqual(row["source"]["review_status"], "pending")
            for turn in row["turns"]:
                self.assertEqual(hashlib.sha256(turn["user"].encode("utf-8")).hexdigest(), turn["original_user_sha256"])
                if turn["target"] is not None:
                    CriteriaRequest.model_validate(turn["target"])
                    valid += 1
        self.assertEqual(valid, 10)
        for row in rows:
            self.assertEqual(row["assessment"]["disposition"], "candidate")
        existing = self.training + self.test
        self.assertFalse({row["family_id"] for row in rows} & {row["family_id"] for row in existing})

    def test_validation_catalogue_and_partial_dialogues(self):
        rows = read_rows("validation_candidates.jsonl")
        examples = [p for row in rows for p in dialogue_examples(row, self.catalogue)]
        self.assertEqual(len(examples), 10)
        request = deepcopy(rows[3]["turns"][0]["target"])
        request["filters"]["league"] = "Ligue 2"
        with self.assertRaises(ClarificationNeeded) as error:
            validate_catalogue(CriteriaRequest.model_validate(request), self.catalogue)
        self.assertEqual(error.exception.field, "filters.league")
        self.assertNotIn("Ligue 2", set(self.catalogue["League"]))

    def test_human_export_preserves_originals_and_confirmed_stamina(self):
        path = ROOT / "full/test_human.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 38)
        self.assertEqual(sum(len(row["turns"]) for row in rows), 40)
        originals = {row["id"]: row for row in self.test}
        for row in rows:
            self.assertEqual(row["source"]["review_status"], "approved")
            for turn in row["turns"]:
                original = originals[row["id"]]["turns"][turn["original_turn_index"] - 1]
                self.assertEqual(turn["user"], original["user"])
                self.assertEqual(turn["target"], original["target"])
                CriteriaRequest.model_validate(turn["target"])
        giroud = next(row for row in rows if row["id"] == "test-s1-16")
        self.assertEqual(giroud["turns"][0]["target"]["preferences"]["attributes"], ["Stamina"])
        manifest = json.loads((ROOT / "full/dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest["files_sha256"]["test_human.jsonl"])


if __name__ == "__main__":
    unittest.main()
