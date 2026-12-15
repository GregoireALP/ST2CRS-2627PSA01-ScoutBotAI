"""Check targeted human-feedback corrections and their reproducibility."""

import copy
import hashlib
import json
import unittest

from src.criteria_schema import (
    ClarificationNeeded, CriteriaRequest, PlayerReference, load_catalogue, resolve_player,
    split_play_styles,
)
from src.data.check_extraction_dataset import FULL, read_jsonl
from src.data.extraction_review_corrections import apply_corrections


class TestHumanFeedbackCorrections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = load_catalogue()
        cls.rows = {split: read_jsonl(FULL / f"{split}.jsonl") for split in ("train", "validation", "test_synthetic")}

    def test_patch_replay_and_idempotence(self):
        summary = json.loads((FULL / "review/human_feedback_summary.json").read_text(encoding="utf-8"))
        for split, info in summary["corrections"].items():
            path = next((FULL / "review/history").glob(f"{split}_{info['before_sha256'][:12]}.jsonl"))
            original = read_jsonl(path)
            fixed = apply_corrections(copy.deepcopy(original), split)
            self.assertEqual(fixed, self.rows[split])
            self.assertEqual(apply_corrections(copy.deepcopy(fixed), split), fixed)
            self.assertEqual(hashlib.sha256((FULL / f"{split}.jsonl").read_bytes()).hexdigest(), info["after_sha256"])

    def test_budget_is_preserved_in_reference_clarifications(self):
        summary = json.loads((FULL / "review/human_feedback_summary.json").read_text(encoding="utf-8"))
        digest = summary["corrections"]["train"]["before_sha256"]
        original = read_jsonl(next((FULL / "review/history").glob(f"train_{digest[:12]}.jsonl")))
        current = {row["id"]: row for row in self.rows["train"]}
        checked = 0
        for row in original:
            turns = row["turns"]
            if len(turns) > 1 and turns[0]["target"].get("clarify") == "players" and turns[0]["target"]["intent"] == "similar":
                budget = turns[0]["target"].get("filters", {}).get("max_budget_eur")
                if budget is not None and "max_budget_eur" not in turns[1]["target"].get("filters", {}):
                    self.assertEqual(current[row["id"]]["turns"][1]["target"]["filters"]["max_budget_eur"], budget)
                    checked += 1
        self.assertEqual(checked, 12)
        row = next(r for r in self.rows["train"] if r["id"] == "train-generated-recommend-0007")
        self.assertEqual(row["turns"][2]["target"]["filters"]["max_budget_eur"], 4000000)
        self.assertEqual(row["turns"][2]["target"]["preferences"]["play_styles"], ["Technical+"])

    def test_ambiguous_names_do_not_invent_players(self):
        for name in ("Mendes", "Williams", "Walker", "Rodri", "Thuram", "Silva"):
            with self.subTest(name=name), self.assertRaises(ClarificationNeeded):
                resolve_player(PlayerReference(name=name), self.catalogue)
        thuram = next(r for r in self.rows["test_synthetic"] if r["id"] == "test-synthetic-099")
        request = CriteriaRequest.model_validate(thuram["turns"][0]["target"])
        self.assertEqual(request.clarify, "players")
        self.assertIsNone(request.players)
        hernandez = next(r for r in self.rows["test_synthetic"] if r["id"] == "test-synthetic-133")
        request = CriteriaRequest.model_validate(hernandez["turns"][0]["target"])
        self.assertEqual(request.clarify, "players")
        self.assertLessEqual(len(request.players or []), 1)

    def test_canonical_labels_and_tactical_context(self):
        for name in ("Azpilicueta", "Grimaldo"):
            resolve_player(PlayerReference(name=name), self.catalogue)
        self.assertIn("OL", set(self.catalogue["Team"]))
        styles = {s for value in self.catalogue["play style"].dropna() for s in split_play_styles(value)}
        self.assertTrue({"Cross Claimer", "Press Proven", "1v1 Close Down", "Intercept"} <= styles)
        rows = {r["id"]: r for r in self.rows["test_synthetic"]}
        for number in (4, 17, 26, 51, 60, 97):
            target = rows[f"test-synthetic-{number:03}"]["turns"][0]["target"]
            self.assertTrue(target["preferences"]["tactical_role"])
            CriteriaRequest.model_validate(target)
        self.assertEqual(rows["test-synthetic-017"]["turns"][1]["target"]["filters"], {"league": None})
        for row in self.rows["test_synthetic"]:
            for turn in row["turns"]:
                if turn["target"]["intent"] == "compare":
                    self.assertNotIn("preferences", turn["target"])
