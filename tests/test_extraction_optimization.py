import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.criteria_schema import load_catalogue
from src.extraction_optimization import (
    attribute_coverage, extract_batch, inference_configs, load_approved_supplement, normalize_output,
    select_best, summarize, validation_errors,
)
from src.data.generate_extraction_supplement import build_rows
from src.data.join_players import normalize_text
from src.extraction_training import evaluation_examples, read_frozen_corpus

ROOT = Path(__file__).resolve().parents[1]


class TestExtractionOptimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = load_catalogue()
        corpus = read_frozen_corpus(ROOT / "data/training/extraction/full")
        cls.train = [pair for row in corpus["train"] for pair in evaluation_examples(row)]

    def test_examples_are_from_training_only(self):
        configs = inference_configs(self.catalogue, self.train)
        train_ids = {row["id"] for row in self.train}
        self.assertEqual(len(configs), 3)
        self.assertTrue(all(example["id"] in train_ids for example in configs[2]["examples"]))

    def test_normalization_preserves_criteria(self):
        text = "```json\n" + json.dumps({
            "intent": "recommend", "filters": {"position": "cb", "club": "psg", "foot": "gauche"},
            "preferences": {"attributes": ["Finishing", "strength"]},
        }) + "\n```"
        result = json.loads(normalize_output(text, self.catalogue))
        self.assertEqual(result["filters"], {"position": "CB", "club": "Paris SG", "foot": "Left"})
        self.assertEqual(result["preferences"]["attributes"], ["Finishing", "Strength"])
        self.assertNotIn("players", result)
        self.assertFalse(validation_errors(json.dumps(result)))
        invalid = '{"intent":"recommend","players":[{"name":"Invented"}]}'
        self.assertTrue(validation_errors(normalize_output(invalid, self.catalogue)))

    def test_retry_uses_only_generated_error(self):
        config = inference_configs(self.catalogue, self.train)[1]
        messages = [{"role": "user", "content": "Je cherche un gardien."}]
        invalid = '{"intent":"recommend","filters":{"position":"Goalkeeper"}}'
        valid = '{"intent":"recommend","filters":{"position":"GK"}}'
        with patch("src.extraction_optimization.generate_batch", side_effect=[[invalid], [valid]]) as generate:
            result = extract_batch(None, None, [messages], config, self.catalogue, None, None)[0]
        self.assertTrue(result["retry"])
        self.assertEqual(json.loads(result["output"]), json.loads(valid))
        self.assertEqual(generate.call_count, 2)
        self.assertIn("filters.position", generate.call_args_list[1].args[2][0][-1]["content"])

    def test_unapproved_supplement_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "supplement.tsv"
            row = {"id": "test", "user": "Je cherche un gardien.", "target_json":
                   '{"intent":"recommend","filters":{"position":"GK"}}',
                   "review_status": "proposed_ai", "reviewed_by": ""}
            with path.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=row.keys(), delimiter="\t")
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "approval"):
                load_approved_supplement(path)
            row.update(review_status="approved_human", reviewed_by="Test reviewer")
            with path.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=row.keys(), delimiter="\t")
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(len(load_approved_supplement(path)), 1)

    def test_selection_rejects_degradation(self):
        def result(name, recommendation, non_recommend):
            return {"config": {"name": name}, "metrics": {
                "all": {"valid_json": 0.9, "intent_accuracy": 0.9, "exact_match": 0.6, "item_f1": 0.8},
                "by_intent": {"recommend": {"exact_match": recommendation, "item_f1": 0.8},
                              "compare": {"exact_match": non_recommend}},
            }}
        base = result("base", 0.2, 0.8)
        good = result("good", 0.5, 0.8)
        worse = result("worse", 0.9, 0.5)
        self.assertEqual(select_best([base, good, worse])["config"]["name"], "good")

    def test_complementary_validation_changes_selection(self):
        def result(name, coverage):
            return {"config": {"name": name}, "metrics": {
                "all": {"valid_json": 0.9, "intent_accuracy": 0.9, "exact_match": 0.6, "item_f1": 0.8},
                "by_intent": {"recommend": {"exact_match": 0.5, "item_f1": 0.8}},
            }, "attribute_validation": {"metrics": {
                "attribute_coverage": {"exact_list_rate": coverage}
            }}}
        self.assertEqual(select_best([result("v1", 0.2), result("v2", 0.7)])["config"]["name"], "v2")

    def test_attribute_coverage_distinguishes_extra_attributes(self):
        target = {"intent": "recommend", "preferences": {"attributes": ["Finishing"]}}
        rows = [
            {"target": target, "valid_json": True, "output": json.dumps(target)},
            {"target": target, "valid_json": True, "output":
             '{"intent":"recommend","preferences":{"attributes":["Finishing","Strength"]}}'},
            {"target": target, "valid_json": False, "output": "{}"},
        ]
        metrics = attribute_coverage(rows)
        self.assertAlmostEqual(metrics["exact_list_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["macro_recall"], 2 / 3)

    def test_generated_datasets_are_disjoint_and_cover_attributes(self):
        from typing import get_args
        from src.criteria_schema import Attribute

        corpus = read_frozen_corpus(ROOT / "data/training/extraction/full")
        known = {normalize_text(turn["user"]) for rows in corpus.values()
                 for dialogue in rows for turn in dialogue["turns"]}
        train, validation = build_rows(), build_rows(True)
        self.assertEqual((len(train), len(validation)), (200, 40))
        all_messages = [normalize_text(row["user"]) for row in train + validation]
        self.assertEqual(len(set(all_messages)), 240)
        self.assertFalse(set(all_messages) & known)
        for rows, filename in [(train, "supplement_v2.tsv"), (validation, "validation_attributes_v2.tsv")]:
            with (ROOT / "data/training/extraction" / filename).open(encoding="utf-8-sig", newline="") as file:
                saved = list(csv.DictReader(file, delimiter="	"))
            self.assertEqual([(r["id"], r["user"], r["target_json"]) for r in saved],
                             [(r["id"], r["user"], r["target_json"]) for r in rows])
            labels = {label for row in rows for label in json.loads(row["target_json"]).get("preferences", {}).get("attributes", [])}
            self.assertEqual(labels, set(get_args(Attribute)))
        self.assertEqual(json.loads(train[160]["target_json"])["preferences"]["attributes"],
                         ["Positioning", "Finishing"])
