import json
import unittest
import pandas as pd

from src.criteria_schema import CriteriaRequest, load_catalogue
from src.dialogue import DATA_NOTES, VALUE_NOTE, NOT_UNDERSTOOD, OUT_OF_SCOPE, TACTICAL, NO_RESULT, NO_PASSAGE, answer, new_state, tactical_reply, recommendation_explanations, topic_ids
from src.data.join_players import normalize_text
from src.extraction_pilot import SYSTEM_PROMPT
from src.extraction_hybrid import hybrid_output
from src.archetypes import load_archetypes
from src.recommender import load_players, recommend_players
from src.tactical_rag import load_cards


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
        cls.archetypes = load_archetypes()

    def run_dialogue(self, turns):
        extractor = ScriptedExtractor([output for _, output in turns])
        state = new_state()
        results = []
        for message, _ in turns:
            results.append(answer(message, state, extractor, self.players, self.catalogue))
        return results, state, extractor

    def test_structured_shortlist_and_comparison(self):
        state = new_state()
        extractor = ScriptedExtractor([{"intent": "recommend", "filters": {"position": "ST", "max_age": 24,
                                       "max_budget_eur": 29999999}, "preferences": {"attributes": ["PAC"], "foot": "Left"}}])
        result = answer("Attaquant rapide, 24 ans maximum, moins de 30 millions, de préférence gaucher",
                        state, extractor, self.players, self.catalogue, archetypes=self.archetypes)
        expected = recommend_players(result["request"], self.players)["player_id"].tolist()
        self.assertEqual(result["player_ids"], expected)
        self.assertNotIn(result["player_details"].iloc[0]["Name"], result["display_reply"])
        self.assertIn("vitesse", result["explanations"][expected[0]]["qualities"][0])
        compared = answer("Compare les deux premiers", state, extractor, self.players, self.catalogue)
        self.assertEqual(compared["player_ids"], expected[:2])
        self.assertIn(result["player_details"].iloc[0]["Name"], compared["display_reply"])
        self.assertIn("vitesse", compared["display_reply"])
        self.assertEqual(state["last_ids"], expected)

    def test_similarity_explanation_uses_reference_position(self):
        results, state, _ = self.run_dialogue([("Un joueur similaire à Pedri",
                                               {"intent": "similar", "players": [{"name": "Pedri"}]})])
        result = results[0]
        self.assertEqual(result["reference"]["Name"], "Pedri")
        for info in result["explanations"].values():
            qualities = " ".join(info["qualities"])
            self.assertNotIn("penalties", qualities)
            self.assertNotIn("finition", qualities)
            self.assertTrue(any(label in qualities for label in ("passes", "vision", "contrôle", "dribble")))
        self.assertEqual(state["last_ids"], result["player_ids"])

    def test_complementary_card_attributes_by_requested_position(self):
        catalogue = self.players.set_index("player_id")
        for position, requested in [("ST", ["PAC", "Finishing"]), ("CB", ["Standing Tackle", "Def Awareness"]),
                                    ("CM", ["Vision", "DRI"]), ("GK", ["GK Reflexes"]), (None, [])]:
            with self.subTest(position=position):
                filters = {"position": position} if position else {"max_budget_eur": 60000000}
                request = CriteriaRequest(intent="recommend", filters=filters,
                                          preferences={"attributes": requested} if requested else {})
                results = recommend_players(request, self.players)
                expected = results.copy(deep=True)
                explanations = recommendation_explanations(results, request, {}, None, self.players)
                pd.testing.assert_frame_equal(results, expected)
                for player_id, info in explanations.items():
                    ratings = info["attribute_ratings"]
                    self.assertEqual([a["attribute"] for a in ratings if a["requested"]], requested)
                    self.assertEqual([a["attribute"] for a in ratings[:len(requested)]], requested)
                    self.assertTrue(4 <= len(ratings) - len(requested) <= 6)
                    self.assertEqual(len({a["label"] for a in ratings}), len(ratings))
                    for attribute in ratings:
                        value = catalogue.loc[player_id, attribute["attribute"]]
                        if pd.isna(value):
                            self.assertTrue(pd.isna(attribute["value"]))
                        else:
                            self.assertEqual(attribute["value"], value)

    def test_formation_advice_uses_catalogue_and_retrieved_card(self):
        cards = {card["id"]: {**card, "passage": card["text"]} for card in load_cards()}
        for name, formation, card, position, evidence in [
            ("Karim Adeyemi", "4-3-3", "T17", "ST", "vitesse (96/100)"),
            ("Pedri", "4-2-3-1", "T18", None, "double pivot"),
            ("Hiroki Ito", "3-5-2", "T19", None, "central axial gauche"),
            ("William Saliba", "4-4-2", "T21", None, "ligne de quatre"),
        ]:
            player_id = int(self.players.loc[self.players["Name"].eq(name), "player_id"].iloc[0])
            advice, sources = tactical_reply(formation, formation, [player_id], self.players,
                                             lambda query: [cards[card]], archetypes=self.archetypes, position=position)
            self.assertEqual([source["id"] for source in sources], [card])
            self.assertIn(cards[card]["text"], advice)
            self.assertIn(name, advice)
            self.assertIn(evidence, advice)
            self.assertIn("À confirmer", advice)
        pedri = int(self.players.loc[self.players["Name"].eq("Pedri"), "player_id"].iloc[0])
        advice, sources = tactical_reply("double pivot 4-2-3-1", "double pivot 4-2-3-1", [pedri], self.players,
                                         lambda query: [cards["T18"], cards["T20"]], archetypes=self.archetypes)
        self.assertEqual([source["id"] for source in sources], ["T18"])
        self.assertNotIn("3-4-3", advice)

    def test_tactical_objectives_and_formation_reformulation_with_real_rag(self):
        from src.tactical_rag import retrieve

        scenarios = [
            ("Comment réagir juste après une perte de balle ?", {"T25", "T26"}),
            ("Quelle réaction adopter après avoir perdu le ballon ?", {"T25", "T26"}),
            ("Comment créer un surnombre sur les côtés face à un bloc bas ?", {"T12", "T05", "T29"}),
            ("Comment attaquer une défense basse en utilisant la largeur ?", {"T12", "T05", "T29"}),
            ("Comment une équipe peut-elle exploiter les appels dans le dos de la défense ?", {"T16"}),
            ("Comment coordonner les courses en profondeur ?", {"T16"}),
            ("Comment sortir d'un pressing haut ?", {"T28"}),
            ("Mon équipe défend en bloc bas : comment bien lancer les contre-attaques ?", {"T27", "T24"}),
            ("Comment jouer en contre-attaque depuis une défense basse ?", {"T27", "T24"}),
            ("L'adversaire nous presse très haut. Comment ressortir proprement le ballon depuis le gardien ?", {"T28", "T01", "T02"}),
            ("Comment relancer depuis nos défenseurs quand les adversaires pressent ?", {"T28", "T01", "T02"}),
            ("Pour défendre les corners, vaut-il mieux un marquage individuel ou en zone ?", {"T31"}),
            ("Comment défendre un corner et récupérer le deuxième ballon ?", {"T31", "T32"}),
        ]
        for question, expected in scenarios:
            with self.subTest(question=question):
                result = answer(question, new_state(), ScriptedExtractor([]), self.players, self.catalogue, retrieve=retrieve)
                self.assertEqual({source["id"] for source in result["sources"]}, expected)
                for source in result["sources"]:
                    self.assertIn(source["passage"], result["reply"])
                    self.assertNotIn(source["url"], result["reply"])
        self.assertEqual(topic_ids(normalize_text("Comment jouer en bloc bas ?")), {"T24"})
        self.assertFalse(topic_ids(normalize_text("Comment défendre en infériorité numérique sur les côtés ?")) & {"T12", "T05", "T29"})
        self.assertFalse(topic_ids(normalize_text("Comment empêcher l'adversaire de créer un surnombre sur les côtés ?")) & {"T12", "T05", "T29"})
        for formation in ("3-5-2", "4-3-3"):
            result = answer(f"Quels sont les points forts et les points faibles d'un {formation} ?", new_state(),
                            ScriptedExtractor([]), self.players, self.catalogue, retrieve=retrieve)
            self.assertIn("Points faibles", result["reply"])
            self.assertTrue(result["sources"])
        result = answer("Comment tirer un corner ?", new_state(), ScriptedExtractor([]), self.players, self.catalogue, retrieve=retrieve)
        self.assertIn("ne couvre pas cette situation", result["reply"])
        self.assertFalse(result["sources"])
        state = new_state()
        extract = ScriptedExtractor([{"intent": "compare", "players": [{"name": "Bukayo Saka"}, {"name": "Phil Foden"}]}])
        compared = answer("Compare Bukayo Saka et Phil Foden.", state, extract, self.players, self.catalogue)
        for question, source in [("Comment utiliser le premier dans un 4-2-3-1 ?", "T18"), ("Et dans un 4-4-2 ?", "T21")]:
            result = answer(question, state, extract, self.players, self.catalogue, archetypes=self.archetypes, retrieve=retrieve)
            self.assertEqual(result["player_ids"], compared["player_ids"][:1])
            self.assertEqual([item["id"] for item in result["sources"]], [source])
            self.assertIn("Bukayo Saka", result["reply"])
            self.assertIn("pied gauche", result["reply"])
        self.assertEqual(len(extract.prompts), 1)

    def test_follow_up_releases_preserve_search(self):
        state = new_state()
        def extract(messages):
            return hybrid_output(messages, '{"intent":"recommend"}', self.catalogue)
        requests = ["Je cherche un milieu central du Bayern Munich en Bundesliga entre 20 et 32 ans à 60 millions, de préférence gaucher, endurant.",
                    "Enlève la limite d'âge.", "Élargis à tous les championnats.", "Retire la contrainte de club.",
                    "Peu importe le budget.", "Je n'ai finalement pas de préférence pour le pied fort."]
        for question in requests:
            result = answer(question, state, extract, self.players, self.catalogue)
            self.assertIsNone(result["clarify"], question)
            self.assertEqual(state["search"].filters.position, "CM")
            self.assertEqual(state["search"].preferences.attributes, ["Stamina"])
        self.assertEqual(state["search"].filters.model_dump(exclude_none=True), {"position": "CM"})
        self.assertIsNone(state["search"].preferences.foot)

    def test_similarity_style_and_reference_position(self):
        def extract(messages):
            return hybrid_output(messages, '{"intent":"recommend"}', self.catalogue)
        result = answer("Je cherche un gardien dans le style d'Ederson en Bundesliga", new_state(), extract, self.players, self.catalogue)
        self.assertEqual(result["reference"]["Team"], "Manchester City")
        self.assertTrue(result["results"]["Position"].eq("GK").all())
        state = new_state()
        first = answer("Je voudrais un arrière droit de moins de 26 ans, bon dans les centres, à 30 millions maximum.", state, extract, self.players, self.catalogue)
        answer("Compare les deux premiers", state, ScriptedExtractor([]), self.players, self.catalogue)
        result = answer("Trouve-moi des profils similaires au premier", state, ScriptedExtractor([]), self.players, self.catalogue)
        self.assertEqual(result["reference"]["Name"], first["results"].iloc[0]["Name"])
        self.assertEqual(state["search"].filters, first["request"].filters)
        self.assertEqual(state["search"].preferences.attributes, ["Crossing"])
        self.assertTrue(result["results"]["Age"].le(25).all())
        self.assertTrue(result["results"]["market_value_ref_eur"].dropna().le(30000000).all())
        state = new_state()
        answer("Un arrière droit obligatoirement droitier à 30 millions maximum", state, extract, self.players, self.catalogue)
        result = answer("Des profils similaires au premier, de préférence gaucher", state, ScriptedExtractor([]), self.players, self.catalogue)
        self.assertIsNone(result["request"].filters.foot)
        self.assertEqual(result["request"].preferences.foot, "Left")
        self.assertEqual(result["request"].filters.max_budget_eur, 30000000)

    def test_finisher_and_goalkeeper_comparison(self):
        def extract(messages):
            return hybrid_output(messages, '{}', self.catalogue)
        result = answer("Entre Erling Haaland et Harry Kane, qui est le meilleur finisseur ?", new_state(), extract, self.players, self.catalogue)
        self.assertEqual(result["comparison_priorities"], ["Finishing"])
        self.assertEqual(result["results"].loc["Finishing"].tolist(), [96, 95])
        self.assertIn("finition (96 contre 95)", result["display_reply"])
        result = answer("Compare Alisson et Thibaut Courtois sur les réflexes et le jeu au pied.", new_state(), extract, self.players, self.catalogue)
        self.assertEqual(result["comparison_priorities"], ["GK Reflexes", "GK Kicking"])
        self.assertIn("réflexes (90 contre 89)", result["display_reply"])
        self.assertIn("jeu au pied (85 contre 76)", result["display_reply"])

    def test_missing_reference_is_not_kept(self):
        state = new_state()
        extract = ScriptedExtractor([{"intent": "similar", "players": [{"name": "Zinédine Zidane"}], "filters": {"max_budget_eur": 30000000}},
                                     {"intent": "similar", "players": [{"name": "Pedri"}]}])
        result = answer("Un profil similaire à Zinédine Zidane à 30 millions maximum", state, extract, self.players, self.catalogue)
        self.assertIn("catalogue EA FC 25", result["reply"])
        self.assertIsNone(state["pending"].players)
        result = answer("Pedri", state, extract, self.players, self.catalogue)
        self.assertEqual(result["reference"]["Name"], "Pedri")
        self.assertEqual(state["search"].filters.max_budget_eur, 30000000)

    def test_recommend_then_refine_then_remove_a_filter(self):
        results, state, _ = self.run_dialogue([
            ("Je cherche un défenseur central, 35 millions maximum",
             {"intent": "recommend", "filters": {"position": "CB", "max_budget_eur": 35000000},
              "preferences": {"attributes": ["Jumping"]}}),
            ("Plutôt moins de 23 ans", {"intent": "refine", "filters": {"max_age": 23}}),
            ("Oublie le budget", {"intent": "refine", "filters": {"max_budget_eur": None}}),
        ])
        self.assertIn("détente", results[0]["reply"])
        self.assertIn("Score", results[0]["reply"])
        for result in results:
            self.assertNotIn(VALUE_NOTE, result["reply"])
        self.assertTrue((results[1]["results"]["Age"] <= 23).all())
        self.assertTrue((results[1]["results"]["market_value_ref_eur"] <= 35000000).all())
        self.assertEqual(state["search"].filters.max_age, 23)
        self.assertIsNone(state["search"].filters.max_budget_eur)
        self.assertEqual(state["search"].preferences.attributes, ["Jumping"])

    def test_unrecognized_preference_does_not_repeat_the_question(self):
        first = {"intent": "recommend", "filters": {"position": "ST", "max_age": 24}, "clarify": "preferences.attributes"}
        for second in ({"intent": "refine"}, {"intent": "refine", "clarify": "preferences.attributes"},
                       {"intent": "out_of_scope"}):
            results, state, _ = self.run_dialogue([
                ("Je cherche un bon attaquant de moins de 25 ans pour un 4-3-3", first),
                ("Sprint et tir", second),
            ])
            self.assertEqual(results[0]["clarify"], "preferences.attributes")
            self.assertIn("Par exemple", results[0]["reply"])
            #the second answer runs the search with the other criteria instead of asking again
            self.assertIsNone(results[1]["clarify"])
            self.assertIn("Je n'ai pas reconnu cette préférence", results[1]["reply"])
            self.assertEqual(len(results[1]["results"]), 5)
            self.assertTrue((results[1]["results"]["Age"] <= 24).all())
            self.assertIsNone(state["pending_field"])
            self.assertIsNone(state["search"].preferences.attributes)

    def test_recognized_preference_answer_completes_the_search(self):
        results, state, _ = self.run_dialogue([
            ("Je cherche un bon attaquant de moins de 25 ans",
             {"intent": "recommend", "filters": {"position": "ST", "max_age": 24}, "clarify": "preferences.attributes"}),
            ("La vitesse et la finition", {"intent": "refine", "preferences": {"attributes": ["PAC", "Finishing"]}}),
        ])
        self.assertNotIn("Je n'ai pas reconnu", results[1]["reply"])
        self.assertEqual(state["search"].preferences.attributes, ["PAC", "Finishing"])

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
        self.assertNotIn(VALUE_NOTE, results[1]["reply"])
        self.assertNotIn("Rodri", results[1]["results"]["Name"].tolist()[:1])
        #the exact club answer is resolved without a second generation
        self.assertEqual(len(extractor.prompts), 1)
        self.assertEqual(extractor.prompts[0][0]["content"], SYSTEM_PROMPT)
        self.assertIn("\nRelance visible : ", state["messages"][1]["content"])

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
        self.assertIn("contraintes d'âge sont incompatibles", results[1]["reply"])
        self.assertIsNone(state["search"].filters.max_age)
        self.assertIsNone(results[1]["results"])

    def test_recommendation_aliases_and_foot_refinement(self):
        def extract(messages):
            return hybrid_output(messages, "{}", self.catalogue, use_model=False)

        for question, position, attribute in [
            ("Je veux un avant-centre âgé d'au moins 30 ans, bon de la tête, à 25 millions maximum.", "ST", "Heading Accuracy"),
            ("Je cherche un joueur du Bayern Munich, défenseur central, sans limite de budget, bon dans les interceptions.", "CB", "Interceptions"),
        ]:
            result = answer(question, new_state(), extract, self.players, self.catalogue)
            self.assertEqual(result["request"].filters.position, position)
            self.assertTrue(result["player_ids"])
            self.assertEqual(result["request"].preferences.attributes, [attribute])
            self.assertTrue(all(any(a["attribute"] == attribute and a["requested"] for a in info["attribute_ratings"])
                                for info in result["explanations"].values()))
            if position == "ST":
                self.assertTrue(result["results"]["Age"].ge(30).all())
                self.assertTrue(result["results"]["market_value_ref_eur"].dropna().le(25000000).all())
            else:
                self.assertTrue(result["results"]["Team"].eq("FC Bayern München").all())
                self.assertIsNone(result["request"].filters.max_budget_eur)
        state = new_state()
        def turn(question):
            return answer(question, state, extract, self.players, self.catalogue)
        turn("Je cherche un ailier gauche de moins de 28 ans à 45 millions maximum, bon en dribble.")
        turn("Finalement, 25 millions maximum.")
        strict = turn("Et uniquement des gauchers.")
        self.assertEqual(state["search"].filters.position, "LW")
        self.assertEqual(state["search"].filters.max_age, 27)
        self.assertEqual(state["search"].filters.max_budget_eur, 25000000)
        self.assertEqual(state["search"].preferences.attributes, ["Dribbling"])
        self.assertTrue(strict["results"]["Preferred foot"].eq("Left").all())
        turn("Je préfère un gaucher.")
        self.assertIsNone(state["search"].filters.foot)
        self.assertEqual(state["search"].preferences.foot, "Left")

    def test_factual_rank_references_keep_the_search(self):
        state = new_state()
        extract = ScriptedExtractor([{"intent": "recommend", "filters": {"position": "CDM", "max_budget_eur": 30000000},
                                       "preferences": {"attributes": ["Interceptions"]}}])
        first = answer("Je cherche un milieu défensif à 30 millions maximum, bon en interceptions.", state, extract, self.players, self.catalogue)
        def turn(question):
            return answer(question, state, extract, self.players, self.catalogue)
        self.assertEqual(turn("Quel est son pied fort ?")["clarify"], "players")
        chosen = first["player_details"].iloc[1]
        result = turn("Le deuxième, quel est son pied fort ?")
        self.assertIn(chosen["Name"], result["reply"])
        self.assertIn("droit" if chosen["Preferred foot"] == "Right" else "gauche", result["reply"])
        self.assertEqual(result["player_ids"], [int(chosen["player_id"])])
        self.assertIn(f"{chosen['Finishing']:.0f}/100", turn("Quelle est sa note de finition ?")["reply"])
        self.assertIn(chosen["Name"], turn("Combien coûte-t-il ?")["reply"])
        self.assertIn("postes secondaires", turn("Peut-il jouer à un autre poste ?")["reply"])
        self.assertEqual(turn("Le 6e, quel est son pied fort ?")["clarify"], "players")
        self.assertEqual(turn("Le dernier.")["player_ids"], [first["player_ids"][-1]])
        self.assertIn(first["player_details"].iloc[-1]["Name"], turn("Quel est son pied fort ?")["reply"])
        self.assertEqual(turn("Le premier.")["player_ids"], [first["player_ids"][0]])
        for wording, column in [("Le moins cher.", "market_value_ref_eur"), ("Le plus jeune.", "Age")]:
            rows = first["player_details"].dropna(subset=[column])
            best = rows.loc[rows[column].eq(rows[column].min()), "player_id"].tolist()
            selected = turn(wording)
            if len(best) == 1:
                self.assertEqual(selected["player_ids"], best)
            else:
                self.assertEqual(selected["clarify"], "players")
        self.assertEqual(state["last_ids"], first["player_ids"])
        self.assertEqual(len(extract.prompts), 1)

    def test_explicit_comparison_priorities_and_club_reference(self):
        state = new_state()
        extract = ScriptedExtractor([
            {"intent": "compare", "players": [{"name": "Erling Haaland"}, {"name": "Kylian Mbappé"}]},
            {"intent": "compare", "players": [{"name": "Hiroki Ito"}, {"name": "William Saliba"}]},
        ])
        result = answer("Compare Erling Haaland et Kylian Mbappé sur la finition et la vitesse.", state, extract, self.players, self.catalogue)
        self.assertEqual(result["comparison_priorities"], ["Finishing", "PAC"])
        self.assertEqual(result["comparison_attributes"][:2], ["Finishing", "PAC"])
        self.assertEqual(result["results"].loc["Finishing"].tolist(), result["player_details"]["Finishing"].tolist())
        self.assertIn("finition", result["display_reply"])
        self.assertIn("vitesse", result["display_reply"])
        result = answer("Compare Hiroki Ito et William Saliba sur la passe, les passes courtes, les passes longues, la défense, les interceptions et la vitesse de pointe.",
                        state, extract, self.players, self.catalogue)
        self.assertEqual(result["comparison_priorities"], ["PAS", "Short Passing", "Long Passing", "DEF", "Interceptions", "Sprint Speed"])
        for phrase in ("passe (", "passes courtes", "passes longues", "défense (", "interceptions", "vitesse de pointe"):
            self.assertIn(phrase, result["display_reply"])
        fact = answer("Celui du Bayern, quel est son pied fort ?", state, extract, self.players, self.catalogue)
        self.assertIn("Hiroki Ito", fact["reply"])
        self.assertIn("gauche", fact["reply"])
        self.assertEqual(len(extract.prompts), 2)

    def test_explicit_incompatible_age_and_budget_bounds(self):
        for question, field, correction, position in [
            ("Je veux un défenseur central, mais il doit avoir moins de 20 ans et au moins 32 ans.", "age_bounds", "Je garde le minimum.", "CB"),
            ("Un milieu central à au moins 40 millions et moins de 20 millions.", "budget_bounds", "20 millions maximum.", "CM"),
        ]:
            state = new_state()
            extract = ScriptedExtractor([])
            result = answer(question, state, extract, self.players, self.catalogue)
            self.assertIsNone(result["results"])
            self.assertEqual(result["clarify"], field)
            self.assertIn("incompatibles", result["reply"])
            self.assertEqual(state["pending"].filters.position, position)
            corrected = answer(correction, state, extract, self.players, self.catalogue)
            self.assertEqual(corrected["request"].filters.position, position)
            self.assertIsNone(state["pending_field"])
            if field == "age_bounds":
                self.assertEqual(corrected["request"].filters.min_age, 32)
            else:
                self.assertEqual(corrected["request"].filters.max_budget_eur, 20000000)
            self.assertEqual(len(extract.prompts), 0)

    def test_invalid_json_other_intents_and_empty_result(self):
        state = new_state()
        extract = ScriptedExtractor(["```json pas du json```", {"intent": "out_of_scope"},
                                    {"intent": "recommend", "filters": {"position": "GK", "max_age": 18}}])
        results = [answer(message, state, extract, self.players, self.catalogue) for message in
                   ["???", "Quel temps fait-il ?", "Comment jouer en 4-3-3 ?", "Un gardien de 18 ans"]]
        self.assertEqual([result["reply"] for result in results], [NOT_UNDERSTOOD, OUT_OF_SCOPE, TACTICAL, NO_RESULT])
        self.assertEqual(len(state["history"]), 8)
        self.assertEqual(len(state["messages"]), 2)

    def test_complete_recruitment_conversation(self):
        state = new_state()
        extract = ScriptedExtractor([
            {"intent": "recommend", "filters": {"max_budget_eur": 15000000}, "clarify": "filters.position"},
            {"intent": "refine", "filters": {"position": "CDM", "max_age": 24}},
            {"intent": "refine", "filters": {"max_budget_eur": 20000000}, "preferences": {"foot": "Left"}},
            {"intent": "recommend", "filters": {"position": "GK", "max_age": 30}},
        ])
        card = next(card for card in load_cards() if card["id"] == "T22")
        calls = []

        def retrieve(query):
            calls.append(query)
            return [{**card, "passage": card["text"], "similarity": .9}]

        def turn(message):
            return answer(message, state, extract, self.players, self.catalogue,
                          archetypes=self.archetypes, retrieve=retrieve)

        self.assertIn("Bonjour", turn("slt !")["reply"])
        first = turn("Salut, je cherche un milieu, 15 millions maxi.")
        self.assertEqual(first["clarify"], "filters.position")
        turn("Merci !")
        second = turn("Plutôt une sentinelle de moins de 25 ans.")
        #the frozen catalogue has no CDM under 25 below this budget
        self.assertEqual(second["player_ids"], [])
        self.assertEqual(second["reply"], NO_RESULT)
        self.assertEqual(state["search"].filters.max_budget_eur, 15000000)
        self.assertTrue((second["results"]["Age"] <= 24).all())
        refined = turn("Finalement je préfère un gaucher et je peux monter à 20 millions.")
        self.assertEqual(state["search"].filters.position, "CDM")
        self.assertEqual(state["search"].filters.max_age, 24)
        self.assertEqual(state["search"].preferences.foot, "Left")
        self.assertEqual(state["search"].filters.max_budget_eur, 20000000)
        expected = recommend_players(state["search"], self.players)
        self.assertEqual(refined["player_ids"], expected["player_id"].tolist())
        self.assertEqual(refined["results"]["score"].tolist(), expected["score"].tolist())
        self.assertEqual(set(refined["archetypes"]), set(refined["player_ids"]))
        self.assertEqual(refined["radar"]["player_id"].tolist(), refined["player_ids"])
        advice = turn("Lequel serait le plus adapté à un pressing haut ?")
        self.assertEqual(advice["sources"][0]["id"], "T22")
        self.assertEqual(advice["sources"][0]["url"], card["url"])
        self.assertEqual(advice["sources"][0]["source"], card["source"])
        self.assertNotIn(card["url"], advice["reply"])
        self.assertIn(card["text"], advice["reply"])
        self.assertIn("endurance", advice["reply"])
        self.assertNotIn("relecture humaine", advice["reply"])
        self.assertEqual(advice["player_ids"], refined["player_ids"])
        comparison = turn("Compare les deux premiers.")
        self.assertEqual(comparison["player_ids"], refined["player_ids"][:2])
        self.assertEqual(len(comparison["results"].columns), 2)
        self.assertNotIn(VALUE_NOTE, comparison["reply"])
        turn("Merci, à bientôt !")
        self.assertEqual(state["last_ids"], refined["player_ids"])
        new = turn("Nouvelle recherche : un gardien de 30 ans maximum.")
        self.assertTrue(new["player_ids"])
        self.assertIsNone(state["search"].filters.max_budget_eur)
        self.assertIsNone(state["search"].preferences.foot)
        self.assertEqual(len(calls), 1)

    def test_unknown_value_and_tactical_coverage(self):
        state = new_state()
        extract = ScriptedExtractor([{"intent": "recommend", "filters": {"club": "Al Ain FC", "max_budget_eur": 0}}])
        #use the real club of the only player without a valuation
        unknown = self.players[self.players["market_value_ref_eur"].isna()].iloc[0]
        extract.outputs[0]["filters"]["club"] = unknown["Team"]
        result = answer("Un joueur de ce club, budget zéro", state, extract, self.players, self.catalogue)
        self.assertIn(int(unknown["player_id"]), result["player_ids"])
        self.assertIn("budget non vérifiable", result["reply"])
        card = next(card for card in load_cards() if card["id"] == "T14")
        result = answer("Comment organiser un pressing haut ?", state, extract, self.players, self.catalogue,
                        retrieve=lambda query: [{**card, "passage": card["text"]}])
        self.assertEqual(result["reply"], NO_PASSAGE)
        self.assertEqual(result["sources"], [])

    def test_extraction_error_and_invalid_input(self):
        state = new_state()

        def failing_extract(messages):
            raise RuntimeError("model error")

        result = answer("Un joueur rapide", state, failing_extract, self.players, self.catalogue)
        self.assertIn("indisponible", result["reply"])
        self.assertIsNone(state["search"])
        self.assertIsNone(answer(None, state, failing_extract, self.players, self.catalogue)["request"])

    def test_short_budget_answer_and_reset_pending(self):
        state = new_state()
        extract = ScriptedExtractor([
            {"intent": "recommend", "filters": {"position": "RB", "max_age": 28}, "clarify": "filters.max_budget_eur"},
            {"intent": "similar", "filters": {"max_budget_eur": 30000000}, "clarify": "players"},
            {"intent": "recommend", "filters": {"position": "ST"}},
        ])
        first = answer("Un arrière droit de 28 ans maximum, budget pas encore décidé", state, extract, self.players, self.catalogue)
        self.assertEqual(first["clarify"], "filters.max_budget_eur")
        answer("35", state, extract, self.players, self.catalogue)
        result = answer("35 millions", state, extract, self.players, self.catalogue)
        self.assertEqual(state["search"].filters.position, "RB")
        self.assertEqual(state["search"].filters.max_age, 28)
        self.assertEqual(state["search"].filters.max_budget_eur, 35000000)
        self.assertTrue((result["results"]["market_value_ref_eur"].dropna() <= 35000000).all())
        self.assertEqual(len(extract.prompts), 1)
        answer("Un profil similaire, référence à déterminer, 30 millions maximum", state, extract, self.players, self.catalogue)
        self.assertEqual(state["pending"].intent, "similar")
        answer("Nouvelle recherche : un avant-centre", state, extract, self.players, self.catalogue)
        self.assertEqual(state["search"].filters.position, "ST")
        self.assertIsNone(state["search"].filters.max_budget_eur)
        self.assertIsNone(state["pending"])

    def test_mixed_request_with_real_retrieval(self):
        from src.tactical_rag import retrieve

        state = new_state()
        extract = ScriptedExtractor([{"intent": "recommend", "filters": {"position": "ST", "max_age": 26}}])
        result = answer("Un avant-centre de 26 ans maximum et comment utiliser un faux neuf ?", state, extract,
                        self.players, self.catalogue, archetypes=self.archetypes, retrieve=retrieve)
        self.assertTrue(result["player_ids"])
        self.assertIn("T14", [source["id"] for source in result["sources"]])
        self.assertTrue(all(source["url"] not in result["reply"] for source in result["sources"]))
        self.assertNotIn(VALUE_NOTE, result["reply"])
        self.assertIn("comment utiliser", state["history"][0]["content"])
        self.assertNotIn("comment utiliser", extract.prompts[0][-1]["content"])

    def test_strict_foot_and_contextual_catalogue_values(self):
        state = new_state()
        extract = ScriptedExtractor([{"intent": "recommend", "filters": {"position": "CM"},
                                      "preferences": {"foot": "Left", "attributes": ["Stamina"]}}])
        result = answer("Je cherche un milieu central obligatoirement gaucher, je préfère endurant", state,
                        extract, self.players, self.catalogue)
        self.assertTrue(result["player_ids"])
        self.assertTrue(result["results"]["Preferred foot"].eq("Left").all())
        self.assertEqual(state["search"].filters.foot, "Left")
        self.assertIsNone(state["search"].preferences.foot)
        selected = answer("Lequel est le plus jeune ?", state, extract, self.players, self.catalogue)
        youngest = result["results"].sort_values("Age").iloc[0]
        self.assertIn(youngest["Name"], selected["reply"])
        self.assertNotIn(VALUE_NOTE, selected["reply"])
        self.assertEqual(selected["player_ids"], result["player_ids"])
        self.assertEqual(len(extract.prompts), 1)

    def test_defence_a_trois_after_comparison_with_real_rag(self):
        from src.tactical_rag import retrieve

        state = new_state()
        extract = ScriptedExtractor([{"intent": "recommend", "filters": {"position": "CB", "max_budget_eur": 40000000}}])
        retrieval_calls = []

        def traced_retrieve(query):
            retrieval_calls.append(query)
            return retrieve(query)

        first = answer("Je cherche un défenseur central à 40 millions maximum", state, extract,
                       self.players, self.catalogue, archetypes=self.archetypes, retrieve=traced_retrieve)
        self.assertNotIn("Profil GMM", first["reply"])
        comparison = answer("Compare le deuxième et le premier", state, extract, self.players, self.catalogue,
                            archetypes=self.archetypes, retrieve=traced_retrieve)
        result = answer("Comment utiliser le premier dans une défense à trois ?", state, extract,
                        self.players, self.catalogue, archetypes=self.archetypes, retrieve=traced_retrieve)
        selected = comparison["player_ids"][0]
        self.assertEqual(result["player_ids"], [selected])
        self.assertEqual(selected, first["player_ids"][1])
        self.assertTrue({"T19", "T20"}.issubset({source["id"] for source in result["sources"]}))
        self.assertIn(self.players.loc[self.players["player_id"].eq(selected), "Name"].iloc[0], result["reply"])
        self.assertTrue(all(source["url"] not in result["reply"] for source in result["sources"]))
        self.assertNotIn("relecture humaine", result["reply"])
        for wording, card in [("Et plus précisément dans un 3-5-2 ?", "T19"), ("3-4-3", "T20"),
                              ("Je préfère le 3-5-2", "T19"), ("Peux-tu préciser dans un 3-4-3 ?", "T20"),
                              ("Comment l'utiliser en 3-5-2 ?", "T19")]:
            follow_up = answer(wording, state, extract, self.players, self.catalogue,
                               archetypes=self.archetypes, retrieve=traced_retrieve)
            self.assertEqual(follow_up["player_ids"], [selected])
            self.assertEqual([source["id"] for source in follow_up["sources"]], [card])
        self.assertEqual(len(retrieval_calls), 1)
        self.assertEqual(len(extract.prompts), 1)
        self.assertEqual(state["search"].filters.max_budget_eur, 40000000)

    def test_tactical_clarification_keeps_evidence_and_player(self):
        state = new_state()
        extract = ScriptedExtractor([{"intent": "compare", "players": [{"name": "Hiroki Ito"}, {"name": "William Saliba"}]}])
        cards = {card["id"]: {**card, "passage": card["text"]} for card in load_cards()}
        calls = []

        def retrieve(query):
            calls.append(query)
            if "défense à trois" in query:
                return [cards["T19"], cards["T20"]]
            if "bloc bas" in query.lower():
                return [cards["T24"]]
            return [cards["T22"]]

        def turn(message):
            return answer(message, state, extract, self.players, self.catalogue,
                          archetypes=self.archetypes, retrieve=retrieve)

        compared = turn("Compare Hiroki Ito et William Saliba")
        first_id, second_id = compared["player_ids"]
        turn("Comment utiliser le premier dans une défense à trois ?")
        precise = turn("Et plus précisément dans un 3-5-2 ?")
        self.assertEqual(precise["player_ids"], [first_id])
        self.assertEqual([source["id"] for source in precise["sources"]], ["T19"])
        self.assertIn("central axial gauche", precise["reply"])
        self.assertIn("passes longues 80/100", precise["reply"])
        self.assertIn("piste à confirmer", precise["reply"])
        self.assertEqual(precise["sources"][0]["url"], cards["T19"]["url"])
        self.assertNotIn(cards["T19"]["url"], precise["reply"])
        self.assertEqual(len(calls), 1)
        changed = turn("Et comment utiliser le deuxième dans une défense à trois ?")
        self.assertEqual(changed["player_ids"], [second_id])
        self.assertIn("central axial droit", changed["reply"])
        self.assertEqual(len(calls), 2)
        #a new tactical topic triggers retrieval; subsequent short selection reuses that card
        block = turn("Et pour le bloc bas ?")
        self.assertEqual(block["player_ids"], [second_id])
        self.assertEqual([source["id"] for source in block["sources"]], ["T24"])
        self.assertNotIn("Ces fiches donnent des repères tactiques", block["reply"])
        self.assertEqual(len(calls), 3)
        block_again = turn("Et plus précisément sur le bloc bas ?")
        self.assertEqual(block_again["player_ids"], [second_id])
        self.assertEqual([source["id"] for source in block_again["sources"]], ["T24"])
        self.assertEqual(len(calls), 3)
        independent = turn("Comment fonctionne le pressing haut ?")
        self.assertEqual(independent["player_ids"], [])
        self.assertEqual([source["id"] for source in independent["sources"]], ["T22"])
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(extract.prompts), 1)

    def test_permanent_data_notes_for_interface(self):
        self.assertIn(VALUE_NOTE, DATA_NOTES)
        self.assertIn("27 septembre 2024", " ".join(DATA_NOTES))
        self.assertIn("évaluations de scouting", " ".join(DATA_NOTES))
        self.assertIn("application réelle", " ".join(DATA_NOTES))

    def test_qualitative_age_preserves_the_other_criteria(self):
        state = new_state()
        extract = ScriptedExtractor([{"intent": "recommend", "filters": {"position": "ST", "max_budget_eur": 29999999},
                                      "preferences": {"attributes": ["PAC"]}}])
        result = answer("Je cherche un jeune attaquant rapide à moins de 30 millions", state, extract,
                        self.players, self.catalogue)
        self.assertEqual(result["clarify"], "filters.max_age")
        self.assertIsNone(result["results"])
        self.assertEqual(state["pending"].filters.position, "ST")
        self.assertEqual(state["pending"].filters.max_budget_eur, 29999999)
        self.assertEqual(state["pending"].preferences.attributes, ["PAC"])
        result = answer("24 ans", state, extract, self.players, self.catalogue)
        self.assertTrue(result["player_ids"])
        self.assertTrue(result["results"]["Age"].le(24).all())
        self.assertTrue(result["results"]["market_value_ref_eur"].dropna().le(29999999).all())
        self.assertEqual(state["search"].filters.position, "ST")
        self.assertEqual(state["search"].preferences.attributes, ["PAC"])
        self.assertEqual(len(extract.prompts), 1)

    def test_qualitative_age_reformulations_and_explicit_bounds(self):
        cases = [
            ("Un attaquant très jeune", {}, None, "filters.max_age"),
            ("Un attaquant pas trop vieux", {}, None, "filters.max_age"),
            ("Un attaquant expérimenté", {}, None, "filters.min_age"),
            ("Un attaquant de début de carrière", {}, None, "filters.max_age"),
            ("Un attaquant pas forcément jeune", {}, None, None),
            ("Un attaquant encore jeune, moins de 25 ans", {"max_age": 24}, None, None),
            ("Un vétéran de 30 ans minimum", {"min_age": 30}, None, None),
            ("Un jeune attaquant de 22 ans", {}, "filters.max_age", None),
            ("Un attaquant de 22 ans", {}, "filters.max_age", None),
        ]
        for wording, filters, initial_clarify, expected in cases:
            with self.subTest(wording=wording):
                output = {"intent": "recommend", "filters": {"position": "ST", **filters}}
                if initial_clarify:
                    output["clarify"] = initial_clarify
                state = new_state()
                result = answer(wording, state, ScriptedExtractor([output]), self.players, self.catalogue)
                self.assertEqual(result["clarify"], expected)
                if expected:
                    self.assertIsNone(result["results"])
                else:
                    self.assertIsNotNone(result["results"])
                if initial_clarify:
                    self.assertEqual(state["search"].filters.min_age, 22)
                    self.assertEqual(state["search"].filters.max_age, 22)

    def test_qualitative_age_after_another_clarification_or_refinement(self):
        state = new_state()
        extract = ScriptedExtractor([
            {"intent": "recommend", "filters": {"max_budget_eur": 40000000}, "clarify": "filters.position"},
            {"intent": "recommend", "filters": {"position": "CDM"}},
            {"intent": "refine"},
        ])
        first = answer("Un jeune milieu à 40 millions maximum", state, extract, self.players, self.catalogue)
        self.assertEqual(first["clarify"], "filters.position")
        self.assertEqual(answer("Milieu défensif", state, extract, self.players, self.catalogue)["clarify"], "filters.max_age")
        answer("25 ans", state, extract, self.players, self.catalogue)
        self.assertEqual(state["search"].filters.max_age, 25)
        self.assertEqual(answer("Plus jeune", state, extract, self.players, self.catalogue)["clarify"], "filters.max_age")
        self.assertEqual(state["search"].filters.max_age, 25)
        final = answer("22 ans", state, extract, self.players, self.catalogue)
        self.assertEqual(state["search"].filters.max_age, 22)
        self.assertEqual(state["search"].filters.max_budget_eur, 40000000)
        self.assertEqual(state["search"].filters.position, "CDM")
        self.assertTrue(final["results"]["Age"].le(22).all())


if __name__ == "__main__":
    unittest.main()
