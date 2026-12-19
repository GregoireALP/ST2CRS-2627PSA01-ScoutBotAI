import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.criteria_schema import CriteriaRequest, load_catalogue
from src.dialogue import answer, new_state
from src.extraction_hybrid import extract_hybrid, hybrid_output, numeric_filters
from src.extraction_hybrid_evaluation import load_questions
from src.recommender import load_players


class TestHybridExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = load_catalogue()

    def extract(self, question, raw="{}", history=None, use_model=True):
        messages = (history or []) + [{"role": "user", "content": question}]
        return CriteriaRequest.model_validate_json(hybrid_output(messages, raw, self.catalogue, use_model)).model_dump(exclude_unset=True)

    def test_numeric_constraints(self):
        self.assertEqual(numeric_filters("moins de 2,75 M€ et entre 19 et 24 ans", False),
                         {"max_budget_eur": 2749999, "min_age": 19, "max_age": 24})
        self.assertEqual(numeric_filters("pas plus de 8 M€ et plus de 23 ans", False),
                         {"max_budget_eur": 8000000, "min_age": 24})
        self.assertEqual(numeric_filters("à moins d'un million et pas plus de 30 ans", False),
                         {"max_budget_eur": 999999, "max_age": 30})

    def test_compare_does_not_lose_correct_players(self):
        raw = '{"intent":"compare","players":[{"name":"Pedri"},{"name":"Jamal Musiala"}],"preferences":{"attributes":["Strength"]}}'
        self.assertEqual(self.extract("Compare Pedri avec Jamal Musiala sur la technique.", raw),
                         {"intent": "compare", "players": [{"name": "Pedri"}, {"name": "Jamal Musiala"}]})

    def test_explicit_constraints_override_wrong_model_values(self):
        raw = '{"intent":"recommend","filters":{"position":"LW","max_budget_eur":999,"foot":"Left"},"preferences":{"attributes":["Strength"]}}'
        result = self.extract("Bonjour, un ailier droit de 9 millions maximum, plutôt droitier, bon dribbleur.", raw)
        self.assertEqual(result["filters"], {"position": "RW", "max_budget_eur": 9000000})
        self.assertEqual(result["preferences"], {"foot": "Right", "attributes": ["Dribbling"]})

    def test_no_invented_attributes_or_position(self):
        raw = '{"intent":"recommend","filters":{"position":"GK"},"preferences":{"attributes":["GK Reflexes"]}}'
        self.assertEqual(self.extract("Il me reste 4 millions d'euros pour recruter.", raw),
                         {"intent": "recommend", "filters": {"max_budget_eur": 4000000}})

    def test_semantic_cue_depends_on_model(self):
        raw = '{"intent":"recommend","preferences":{"attributes":["Stamina"]}}'
        question = "Je cherche un milieu central qui résiste à la fatigue."
        self.assertEqual(self.extract(question, raw)["preferences"]["attributes"], ["Stamina"])
        self.assertNotIn("preferences", self.extract(question, raw, use_model=False))

    def test_role_preserved_and_catalogue_alias(self):
        raw = '{"intent":"recommend","preferences":{"tactical_role":"sentinelle"}}'
        result = self.extract("Je veux un milieu défensif du PSG avec un rôle de sentinelle.", raw)
        self.assertEqual(result["filters"], {"position": "CDM", "club": "Paris SG"})
        self.assertEqual(result["preferences"], {"tactical_role": "sentinelle"})

    def test_negation_and_ambiguity(self):
        self.assertEqual(self.extract("Un gardien ou un arrière droit, je dois encore choisir."),
                         {"intent": "recommend", "clarify": "filters.position"})
        result = self.extract("Un milieu défensif, endurant, pas besoin de bon dribbleur.")
        self.assertEqual(result["preferences"]["attributes"], ["Stamina"])
        self.assertEqual(self.extract("Un attaquant, sauf au PSG.")["clarify"], "filters.club")

    def test_refine_preserves_existing_attribute_on_addition(self):
        history = [{"role": "user", "content": "Un joueur rapide."},
                   {"role": "assistant", "content": '{"intent":"recommend","preferences":{"attributes":["PAC"]}}'}]
        self.assertEqual(self.extract("Ajoute aussi l'endurance.", '{"intent":"refine"}', history),
                         {"intent": "refine", "preferences": {"attributes": ["PAC", "Stamina"]}})

    def test_callback_in_dialogue(self):
        players = load_players()
        config = {"system_prompt": "Extract criteria."}
        with patch("src.extraction_hybrid.generate_batch", return_value=['{"intent":"recommend"}']) as generate:
            def callback(messages):
                return extract_hybrid(None, None, messages, config, self.catalogue, "cpu", None)

            result = answer("Je cherche un gardien de 25 ans minimum.", new_state(), callback, players, self.catalogue)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(result["request"].filters.position, "GK")
        self.assertTrue((result["results"]["Age"] >= 25).all())

    def test_approved_question_fingerprints(self):
        directory = Path(__file__).resolve().parents[1] / "data/training/extraction"
        self.assertEqual(len(load_questions(directory / "hybrid_development.tsv")), 100)
        self.assertEqual(len(load_questions(directory / "hybrid_test.tsv")), 50)
