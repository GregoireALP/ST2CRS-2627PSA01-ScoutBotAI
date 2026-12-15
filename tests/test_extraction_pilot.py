import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.criteria_schema import ClarificationNeeded, CriteriaRequest, load_catalogue, update_search, validate_catalogue
from src.data.join_players import normalize_text
from src.extraction_pilot import dialogue_examples, read_dialogues


class TestExtractionPilot(unittest.TestCase):
    def setUp(self):
        self.catalogue = pd.DataFrame([
            (1, "Rodri", "Manchester City", "Premier League", "Aerial"),
            (2, "Rodri", "Real Betis", "LALIGA EA SPORTS", None),
        ], columns=["player_id", "Name", "Team", "League", "play style"])

    def read_rows(self, *rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            return read_dialogues([path])

    def example(self, example_id, family_id, split, user="Un milieu défensif", status="approved"):
        return {
            "id": example_id,
            "family_id": family_id,
            "split": split,
            "source": {"kind": "manual", "review_status": status, "reviewed_by": "Test"},
            "turns": [{"user": user, "target": {"intent": "recommend", "filters": {"position": "CDM"}}}],
        }

    def test_splits_are_disjoint_and_pending_rows_are_skipped(self):
        train = self.example("a", "one", "train")
        validation = self.example("b", "two", "validation", user="Je cherche un milieu défensif pour mon équipe")
        pending = self.example("c", "three", "train", status="pending")
        self.assertEqual(self.read_rows(train, validation, pending), {"train": [train], "validation": [validation]})

    def test_same_family_cannot_cross_splits(self):
        with self.assertRaisesRegex(ValueError, "Family"):
            self.read_rows(self.example("a", "one", "train"), self.example("b", "one", "validation"))

    def test_same_coach_prefix_cannot_cross_splits_even_with_different_family_ids(self):
        with self.assertRaisesRegex(ValueError, "context repeated"):
            self.read_rows(self.example("a", "one", "train"), self.example("b", "two", "validation"))

    def test_final_test_rows_are_not_read_by_pilot(self):
        with self.assertRaisesRegex(ValueError, "only accept train or validation"):
            self.read_rows(self.example("a", "one", "test"))

    def test_synthetic_dialogue_requires_a_reviewed_parent_in_its_train_family(self):
        parent = self.example("a", "one", "train")
        child = self.example("b", "one", "train", user="Je veux un milieu défensif")
        child["source"].update(kind="synthetic", parent_id="a")
        self.assertEqual(self.read_rows(parent, child)["train"], [parent, child])
        child["source"]["parent_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "reviewed parent"):
            self.read_rows(parent, child)

    def test_multiturn_prompt_keeps_history_and_explicit_null(self):
        row = self.example("a", "one", "train")
        row["turns"][0]["target"]["filters"]["max_budget_eur"] = 20_000_000
        row["turns"].append({
            "user": "Enlève mon plafond",
            "target": {"intent": "refine", "filters": {"max_budget_eur": None}},
        })
        first, second = dialogue_examples(row, self.catalogue)
        self.assertEqual([msg["role"] for msg in first["prompt"]], ["system", "user"])
        self.assertEqual([msg["role"] for msg in second["prompt"]], ["system", "user", "assistant", "user"])
        self.assertEqual(json.loads(second["completion"][0]["content"])["filters"], {"max_budget_eur": None})

    def test_ambiguity_reply_is_only_in_later_prompt(self):
        row = self.example("a", "one", "validation")
        question = "Tu parles de Manchester City ou du Real Betis ?"
        row["turns"] = [
            {"user": "Un joueur comme Rodri", "target": {"intent": "similar", "players": [{"name": "Rodri"}]},
             "reply": question},
            {"user": "Celui de Manchester City", "target": {"intent": "similar", "players": [
                {"name": "Rodri", "club": "Manchester City"}]}},
        ]
        first, second = dialogue_examples(row, self.catalogue)
        self.assertNotIn(question, first["completion"][0]["content"])
        self.assertIn(question, second["prompt"][2]["content"])

    def test_ambiguous_request_requires_documented_reply(self):
        row = self.example("a", "one", "train")
        row["turns"][0]["target"] = {"intent": "similar", "players": [{"name": "Rodri"}]}
        with self.assertRaisesRegex(ValueError, "expected a clarification"):
            dialogue_examples(row, self.catalogue)


class TestPublishedPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        folder = root / "data" / "training" / "extraction"
        cls.dialogues = read_dialogues([
            folder / "seeds_extraction.jsonl",
            folder / "train_synthetic.jsonl",
            folder / "pilot_validation.jsonl",
        ])
        cls.catalogue = load_catalogue(root / "data" / "processed" / "players.parquet")

    def test_pilot_counts_and_targets(self):
        for split, expected in (("train", 50), ("validation", 3)):
            with self.subTest(split=split):
                pairs = [pair for row in self.dialogues[split] for pair in dialogue_examples(row, self.catalogue)]
                self.assertEqual(len(pairs), expected)

    def test_published_age_conflict_without_clarify(self):
        row = next(row for row in self.dialogues["validation"] if row["id"] == "pilote-val-02")
        active = CriteriaRequest.model_validate(row["turns"][0]["target"])
        changes = dict(row["turns"][1]["target"])
        changes.pop("clarify")
        with self.assertRaisesRegex(ValidationError, "min_age must not exceed max_age"):
            update_search(active, CriteriaRequest.model_validate(changes))
        with self.assertRaises(ClarificationNeeded) as error:
            update_search(active, CriteriaRequest.model_validate(row["turns"][1]["target"]))
        self.assertEqual(error.exception.field, "filters.min_age")
        self.assertEqual((active.filters.min_age, active.filters.max_age), (25, 30))

    def test_published_dembele_reference(self):
        names = self.catalogue["Name"].map(normalize_text)
        matches = self.catalogue.loc[names.str.contains(r"\bdembele\b"), "player_id"]
        self.assertEqual(matches.tolist(), [288230])
        row = next(row for row in self.dialogues["train"] if row["id"] == "pilote-s15")
        complete = CriteriaRequest.model_validate(row["turns"][1]["target"])
        self.assertEqual(validate_catalogue(complete, self.catalogue)[1], [288230, 433177])
