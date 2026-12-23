import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.criteria_schema import CriteriaRequest, load_catalogue
from src.dialogue import answer, new_state
from src.extraction_hybrid import budget_bounds, extract_hybrid, hybrid_output, numeric_filters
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
        self.assertEqual(numeric_filters("pas moins de 30 ans et moins de 25 millions", False),
                         {"max_budget_eur": 24999999, "min_age": 30})
        self.assertEqual(budget_bounds("au moins 40 millions et moins de 20 millions"),
                         {"min": 40000000, "max": 19999999})
        self.assertEqual(budget_bounds("au moins 40 et moins de 20 millions"),
                         {"min": 40000000, "max": 19999999})
        self.assertEqual(numeric_filters("au moins 32 et moins de 20 ans", False),
                         {"min_age": 32, "max_age": 19})

    def test_heading_synonyms_and_distinct_ratings(self):
        for wording in ("bon de la tête", "fort de la tête", "bon dans le jeu aérien", "bon dans les airs"):
            result = self.extract(f"Je veux un avant-centre âgé d'au moins 30 ans, {wording}, à 25 millions maximum.")
            self.assertEqual(result["preferences"]["attributes"], ["Heading Accuracy"])
            self.assertEqual(result["filters"], {"position": "ST", "min_age": 30, "max_budget_eur": 25000000})
        result = self.extract("Un défenseur central avec du jeu de tête, de la détente et de la force")
        self.assertEqual(result["preferences"]["attributes"], ["Heading Accuracy", "Jumping", "Strength"])
        result = self.extract("Un attaquant avec des tirs de loin, de la finition et une bonne vitesse de pointe")
        self.assertEqual(result["preferences"]["attributes"], ["Long Shots", "Finishing", "Sprint Speed"])

    def test_verified_club_aliases_and_unlimited_budget(self):
        for club in ("Bayern Munich", "FC Bayern München", "Bayern", "Bayern Munchen"):
            result = self.extract(f"Je cherche un joueur du {club}, défenseur central, sans limite de budget, bon dans les interceptions.")
            self.assertEqual(result["filters"], {"position": "CB", "club": "FC Bayern München"})
            self.assertEqual(result["preferences"]["attributes"], ["Interceptions"])
        self.assertEqual(self.extract("Un milieu central de Manchester United")["filters"]["club"], "Man Utd")
        self.assertEqual(self.extract("Un attaquant du Paris Saint-Germain")["filters"]["club"], "Paris SG")
        self.assertEqual(self.extract("Un défenseur central de Manchester", '{"intent":"recommend","filters":{"club":"Manchester"}}')["clarify"], "filters.club")
        self.assertEqual(self.extract("Un défenseur central de Manchester", '{"intent":"recommend","filters":{"club":"Manchester City"}}')["clarify"], "filters.club")
        self.assertEqual(self.extract("Un défenseur central de Manchester City")["filters"]["club"], "Manchester City")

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

    def test_foot_refinement_accepts_plural_and_strict_wording(self):
        history = [{"role": "user", "content": "Un ailier gauche rapide."},
                   {"role": "assistant", "content": '{"intent":"recommend","filters":{"position":"LW"},"preferences":{"attributes":["PAC"]}}'}]
        for wording in ("Et uniquement des gauchers.", "Des gauchers exclusivement.", "Seulement des gauchers."):
            self.assertEqual(self.extract(wording, '{"intent":"recommend"}', history),
                             {"intent": "refine", "filters": {"foot": "Left"}})
        self.assertEqual(self.extract("Je préfère des droitiers.", '{"intent":"out_of_scope"}', history),
                         {"intent": "refine", "preferences": {"foot": "Right"}})

    def test_role_and_distribution_vocabulary(self):
        for wording in ("costaud et bon à la relance", "fort physiquement et excellent en relance"):
            data = self.extract(f"Je voudrais un défenseur central {wording} de Serie A, si possible gaucher.")
            self.assertEqual(data["filters"], {"position": "CB", "league": "Serie A Enilive"})
            self.assertEqual(data["preferences"]["foot"], "Left")
            self.assertEqual(data["preferences"]["attributes"], ["Strength", "Short Passing", "Long Passing"])
        self.assertEqual(self.extract("Je cherche un gardien bon à la relance")['preferences']['attributes'], ["GK Kicking"])
        self.assertEqual(self.extract("Je veux un meneur de jeu de 29 ans ou plus avec de la vision")['filters']['position'], "CAM")
        self.assertEqual(self.extract("Je veux un milieu central meneur de jeu avec de la vision")['filters']['position'], "CM")
        self.assertEqual(self.extract("Je cherche un meneur de jeu reculé")['clarify'], "filters.position")
        self.assertEqual(self.extract("Je cherche un gardien dans le style d'Ederson en Bundesliga")['intent'], "similar")
        self.assertEqual(self.extract("Un joueur du style de Virgil van Dijk")['players'], [{"name": "Virgil van Dijk"}])

    def test_selective_filter_removal(self):
        history = [{"role": "assistant", "content": '{"intent":"recommend","filters":{"position":"CM","min_age":20,"max_age":27}}'}]
        cases = [("Enlève la limite d'âge", {"min_age": None, "max_age": None}),
                 ("Supprime l'âge maximum", {"max_age": None}),
                 ("Retire la borne minimale d'âge", {"min_age": None}),
                 ("Élargis à tous les championnats", {"league": None}),
                 ("Retire la contrainte de club", {"club": None}),
                 ("Peu importe le budget", {"max_budget_eur": None}),
                 ("Je n'ai finalement pas de préférence pour le pied fort", {"foot": None})]
        for wording, expected in cases:
            with self.subTest(wording=wording):
                result = self.extract(wording, '{"intent":"out_of_scope"}', history)
                self.assertEqual(result['intent'], 'refine')
                self.assertEqual(result['filters'], expected)
        self.assertEqual(self.extract("Peu importe le pied fort", history=history)['preferences'], {"foot": None})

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
