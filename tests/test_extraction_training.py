import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.extraction_pilot import dialogue_examples
from src.extraction_training import (
    compare_prediction,
    criteria_items,
    evaluation_examples,
    frozen_sha256,
    read_frozen_corpus,
    score_predictions,
)


FULL = Path(__file__).resolve().parents[1] / "data" / "training" / "extraction" / "full"


class TestExtractionTraining(unittest.TestCase):
    def test_frozen_corpus_is_complete_and_disjoint(self):
        dialogues = read_frozen_corpus(FULL)
        counts = {}
        for split, rows in dialogues.items():
            counts[split] = sum(len(row["turns"]) for row in rows)
        self.assertEqual(counts, {"train": 2000, "validation": 240, "test": 300})
        human_turns = sum(len(row["turns"]) for row in dialogues["test"] if row["test_origin"] == "human")
        self.assertEqual(human_turns, 40)

    def test_hash_does_not_depend_on_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            windows = Path(folder) / "windows.jsonl"
            linux = Path(folder) / "linux.jsonl"
            windows.write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n')
            linux.write_bytes(b'{"a": 1}\n{"b": 2}\n')
            self.assertEqual(frozen_sha256(windows), frozen_sha256(linux))

    def test_changed_frozen_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "full"
            shutil.copytree(FULL, copy)
            with (copy / "train.jsonl").open("a", encoding="utf-8") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "train.jsonl"):
                read_frozen_corpus(copy)

    def test_evaluation_prompts_match_training_prompts(self):
        catalogue = pd.DataFrame([
            (1, "Rodri", "Manchester City", "Premier League", "Aerial"),
            (2, "Rodri", "Real Betis", "LALIGA EA SPORTS", None),
        ], columns=["player_id", "Name", "Team", "League", "play style"])
        dialogue = {
            "id": "a", "family_id": "one",
            "turns": [
                {"user": "Un joueur comme Rodri", "target": {"intent": "similar", "players": [{"name": "Rodri"}]},
                 "reply": "Tu parles de Manchester City ou du Real Betis ?"},
                {"user": "Celui de Manchester City", "target": {"intent": "similar", "players": [
                    {"name": "Rodri", "club": "Manchester City"}]}},
            ],
        }
        training = dialogue_examples(dialogue, catalogue)
        evaluation = evaluation_examples(dialogue)
        for train_pair, eval_pair in zip(training, evaluation):
            self.assertEqual(train_pair["prompt"], eval_pair["prompt"])
            self.assertEqual(train_pair["completion"], eval_pair["completion"])

    def test_last_clarification_without_reply_is_accepted(self):
        dialogue = {
            "id": "b", "family_id": "two",
            "turns": [{"user": "Trouve-moi un bon joueur.",
                       "target": {"intent": "recommend", "clarify": "filters.position"}}],
        }
        self.assertEqual(len(evaluation_examples(dialogue)), 1)

    def test_items_split_lists_and_players(self):
        target = {
            "intent": "compare",
            "preferences": {"attributes": ["Finishing", "Positioning"]},
            "players": [{"name": "Rodri", "club": "Manchester City"}, {"name": "Kimmich"}],
        }
        self.assertEqual(criteria_items(target), {
            ("intent", "compare"),
            ("preferences.attributes", "Finishing"),
            ("preferences.attributes", "Positioning"),
            ("players", "Rodri", "Manchester City"),
            ("players", "Kimmich", None),
        })

    def test_scores_on_perfect_partial_and_invalid_answers(self):
        target = {"intent": "recommend", "filters": {"position": "ST", "max_age": 25}}
        perfect = compare_prediction(json.dumps(target), target)
        partial = compare_prediction('{"intent": "recommend", "filters": {"position": "ST", "max_age": 30}}', target)
        invalid = compare_prediction("```json\n{}\n```", target)
        self.assertTrue(perfect["exact_match"])
        self.assertFalse(partial["exact_match"])
        self.assertFalse(invalid["valid_json"])

        scores = score_predictions([perfect, partial, invalid])
        self.assertAlmostEqual(scores["valid_json"], 2 / 3)
        self.assertAlmostEqual(scores["intent_accuracy"], 2 / 3)
        self.assertAlmostEqual(scores["exact_match"], 1 / 3)
        #3 + 2 true items, 6 predicted items, 9 target items
        self.assertAlmostEqual(scores["item_precision"], 5 / 6)
        self.assertAlmostEqual(scores["item_recall"], 5 / 9)
        self.assertIsNone(scores["clarify_recall"])

    def test_clarification_scores(self):
        target = {"intent": "recommend", "clarify": "filters.position"}
        good = compare_prediction(json.dumps(target), target)
        missed = compare_prediction('{"intent": "recommend", "filters": {"position": "ST"}}', target)
        scores = score_predictions([good, missed])
        self.assertEqual(scores["clarify_recall"], 0.5)
        self.assertEqual(scores["clarify_precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
