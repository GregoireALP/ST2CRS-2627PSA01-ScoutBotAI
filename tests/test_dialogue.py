import json
import unittest

from src.criteria_schema import load_catalogue
from src.dialogue import NOT_UNDERSTOOD, OUT_OF_SCOPE, TACTICAL, NO_RESULT, INCONSISTENT, answer, new_state
from src.extraction_pilot import SYSTEM_PROMPT
from src.recommender import load_players


class ScriptedExtractor:
    """Return prepared JSON answers and keep the prompts it received."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def __call__(self, messages):
        self.prompts.append(messages)
        output = self.outputs.pop(0)
        if isinstance(output, dict):
            return json.dumps(output, ensure_ascii=False)
        return output


class TestDialogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.players = load_players()
        cls.catalogue = load_catalogue()

    def run_dialogue(self, turns):
        extractor = ScriptedExtractor([output for _, output in turns])
        state = new_state()
        results = []
        for message, _ in turns:
            results.append(answer(message, state, extractor, self.players, self.catalogue))
        return results, state, extractor

    def test_recommend_then_refine_then_remove_a_filter(self):
        results, state, _ = self.run_dialogue([
            ("Je cherche un défenseur central, 35 millions maximum",
             {"intent": "recommend", "filters": {"position": "CB", "max_budget_eur": 35000000},
              "preferences": {"attributes": ["Jumping"]}}),
            ("Plutôt moins de 23 ans", {"intent": "refine", "filters": {"max_age": 23}}),
            ("Oublie le budget", {"intent": "refine", "filters": {"max_budget_eur": None}}),
        ])
        self.assertIn("Jumping", results[0]["reply"])
        self.assertTrue((results[1]["results"]["Age"] <= 23).all())
        self.assertTrue((results[1]["results"]["market_value_ref_eur"] <= 35000000).all())
        self.assertEqual(state["search"].filters.max_age, 23)
        self.assertIsNone(state["search"].filters.max_budget_eur)
        self.assertEqual(state["search"].preferences.attributes, ["Jumping"])

    def test_ambiguous_player_asks_for_the_club(self):
        results, state, extractor = self.run_dialogue([
            ("Un joueur comme Rodri", {"intent": "similar", "players": [{"name": "Rodri"}]}),
            ("Celui de Manchester City",
             {"intent": "similar", "players": [{"name": "Rodri", "club": "Manchester City"}]}),
        ])
        self.assertEqual(results[0]["clarify"], "players")
        self.assertIn("Manchester City", results[0]["reply"])
        self.assertIn("Real Betis", results[0]["reply"])
        self.assertIn("similarité", results[1]["reply"])
        self.assertNotIn("Rodri", results[1]["results"]["Name"].tolist()[:1])
        #the second prompt follows the training format: system, user, json with the visible question, user
        second_prompt = extractor.prompts[1]
        self.assertEqual([message["role"] for message in second_prompt], ["system", "user", "assistant", "user"])
        self.assertEqual(second_prompt[0]["content"], SYSTEM_PROMPT)
        self.assertIn("\nRelance visible : ", second_prompt[2]["content"])

    def test_search_state_is_kept_after_a_clarification(self):
        results, state, _ = self.run_dialogue([
            ("Un latéral gauche", {"intent": "recommend", "filters": {"position": "LB"}}),
            ("Change le pied", {"intent": "refine", "clarify": "filters.foot"}),
        ])
        self.assertEqual(results[1]["clarify"], "filters.foot")
        self.assertEqual(state["search"].filters.position, "LB")

    def test_comparison_completed_in_two_turns(self):
        results, state, _ = self.run_dialogue([
            ("Compare Haaland avec quelqu'un",
             {"intent": "compare", "players": [{"name": "Erling Haaland"}], "clarify": "players"}),
            ("Avec Mbappé", {"intent": "compare", "players": [{"name": "Kylian Mbappé"}]}),
        ])
        self.assertEqual(results[0]["clarify"], "players")
        self.assertIn("Erling Haaland", results[1]["reply"])
        self.assertIn("Kylian Mbappé", results[1]["reply"])
        self.assertIsNone(state["compare_draft"])

    def test_refine_without_search_asks_to_start_one(self):
        results, state, _ = self.run_dialogue([("Plus jeune", {"intent": "refine", "filters": {"max_age": 22}})])
        self.assertEqual(results[0]["clarify"], "search")
        self.assertIsNone(state["search"])

    def test_inconsistent_refinement_keeps_the_search(self):
        results, state, _ = self.run_dialogue([
            ("Un attaquant de plus de 25 ans", {"intent": "recommend", "filters": {"position": "ST", "min_age": 25}}),
            ("Moins de 20 ans", {"intent": "refine", "filters": {"max_age": 20}}),
        ])
        self.assertEqual(results[1]["reply"], INCONSISTENT)
        self.assertIsNone(state["search"].filters.max_age)

    def test_invalid_json_other_intents_and_empty_result(self):
        results, state, _ = self.run_dialogue([
            ("???", "```json pas du json```"),
            ("Quel temps fait-il ?", {"intent": "out_of_scope"}),
            ("Comment jouer en 4-3-3 ?", {"intent": "tactical_advice"}),
            ("Un gardien de 18 ans", {"intent": "recommend", "filters": {"position": "GK", "max_age": 18}}),
        ])
        self.assertEqual([result["reply"] for result in results], [NOT_UNDERSTOOD, OUT_OF_SCOPE, TACTICAL, NO_RESULT])
        self.assertEqual(len(state["messages"]), 8)


if __name__ == "__main__":
    unittest.main()
