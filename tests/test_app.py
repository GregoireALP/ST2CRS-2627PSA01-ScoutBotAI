import base64
import json
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.tactical_rag import load_cards


def scripted_extractor(outputs):
    """Return prepared JSON answers instead of running Qwen."""
    outputs = list(outputs)

    def extract(messages):
        return json.dumps(outputs.pop(0), ensure_ascii=False)
    return extract


def fake_retrieve(query, top_k=3, min_similarity=0.80):
    card = next(card for card in load_cards() if card["id"] == "T22")
    return [{**card, "passage": card["text"]}]


class TestApp(unittest.TestCase):
    def run_app(self, messages, outputs):
        #replace the model and the tactical index by light fakes loaded through the same functions
        st.cache_resource.clear()
        with patch("src.extraction_model.load_extractor", return_value=scripted_extractor(outputs)), \
                patch("src.tactical_rag.load_index"), patch("src.tactical_rag.load_reranker"), \
                patch("src.tactical_rag.retrieve", fake_retrieve):
            app = AppTest.from_file("../app.py", default_timeout=300).run()
            for message in messages:
                app.chat_input[0].set_value(message).run()
        return app

    def test_recommendation_shows_tables_and_active_search(self):
        app = self.run_app(["Je cherche un milieu défensif de moins de 25 ans à 20 millions maximum"],
                           [{"intent": "recommend", "filters": {"position": "CDM", "max_age": 24,
                                                                "max_budget_eur": 20000000}}])
        self.assertFalse(app.exception)
        self.assertIn("Voici ma sélection", app.chat_message[1].markdown[0].value)
        self.assertEqual(app.segmented_control[0].options, ["Joueurs", "Terrain", "Radar", "Profils GMM"])
        players = app.session_state.turns[1]["players"]
        self.assertEqual(len(players), 5)
        self.assertTrue((players["Âge"] <= 24).all())
        cards = [m.value for m in app.chat_message[1].markdown if "class='scout-card'" in m.value]
        self.assertEqual(len(cards), 5)
        self.assertTrue(all("Score de recommandation" in card and "Note EA FC" in card for card in cards))
        self.assertTrue(all("Poste principal" in card and "Postes secondaires" in card for card in cards))
        self.assertTrue(all("Repères du poste" in card and "scout-quality-priority" not in card for card in cards))
        sidebar = " ".join(item.value for item in app.sidebar.markdown)
        self.assertIn("Âge maximum", sidebar)
        self.assertIn("20 M€", sidebar)
        #the scripted extractor has no remaining answers, so view changes must use stored data
        app.segmented_control[0].set_value("Terrain").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.image[0].value[0].startswith("data:image/svg+xml;base64,"))
        app.segmented_control[0].set_value("Radar").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.image[0].value[0].startswith("data:image/svg+xml;base64,"))
        self.assertEqual(len(app.multiselect[0].value), 2)
        app.multiselect[0].set_value([int(players.iloc[2]["ID"])]).run()
        self.assertFalse(app.exception)
        app.segmented_control[0].set_value("Profils GMM").run()
        self.assertFalse(app.exception)
        svg_url = app.image[0].value[0]
        self.assertTrue(svg_url.startswith("data:image/svg+xml;base64,"))
        svg = base64.b64decode(svg_url.split(",", 1)[1]).decode("utf-8")
        self.assertNotIn("<!-- 0,0 % -->", svg)
        profiles = app.session_state.turns[1]["profiles"]
        legend = next(m.value for m in app.chat_message[1].markdown if "<div class='scout-legend'>" in m.value)
        from src.dialogue import ARCHETYPES
        for profile in profiles["Profil"].unique():
            positive = profiles.loc[profiles["Profil"].eq(profile), "Probabilité %"].gt(0).any()
            self.assertEqual(ARCHETYPES[profile] in legend, positive)
        app.segmented_control[0].set_value("Radar").run()
        self.assertEqual(app.multiselect[0].value, [int(players.iloc[2]["ID"])])
        self.assertEqual(len(app.session_state.turns), 2)

    def test_small_budget_and_absent_reference_in_sidebar(self):
        app = self.run_app(["Je cherche un avant-centre à 1000 euros maximum", "Un profil similaire à Zinédine Zidane"],
                           [{"intent": "recommend", "filters": {"position": "ST", "max_budget_eur": 1000}},
                            {"intent": "similar", "players": [{"name": "Zinédine Zidane"}]}])
        self.assertFalse(app.exception)
        sidebar = " ".join(item.value for item in app.sidebar.markdown)
        self.assertNotIn("Zinédine Zidane", sidebar)
        self.assertIsNone(app.session_state.state["pending"].players)
        app = self.run_app(["Je cherche un avant-centre à 1000 euros maximum"],
                           [{"intent": "recommend", "filters": {"position": "ST", "max_budget_eur": 1000}}])
        self.assertIn("1 000 €", " ".join(item.value for item in app.sidebar.markdown))

    def test_recommendation_cards_highlight_requested_attributes(self):
        app = self.run_app(["Je cherche un attaquant rapide de 24 ans maximum à moins de 30 millions, de préférence gaucher"],
                           [{"intent": "recommend", "filters": {"position": "ST", "max_age": 24, "max_budget_eur": 29999999},
                             "preferences": {"attributes": ["PAC"], "foot": "Left"}}])
        self.assertFalse(app.exception)
        cards = [m.value for m in app.chat_message[1].markdown if "class='scout-card'" in m.value]
        self.assertEqual(len(cards), 5)
        self.assertIn("Karim Adeyemi", cards[0])
        self.assertIn("scout-quality scout-quality-priority'><b>Vitesse 96</b>", cards[0])
        self.assertIn("Repères du poste", cards[0])
        self.assertIn("Finition 73", cards[0])
        self.assertTrue(all(card.count("scout-quality-priority") == 1 for card in cards))

    def test_similarity_radar_includes_reference_and_keeps_rank(self):
        app = self.run_app(["Trouve-moi un joueur similaire à Pedri", "Uniquement des joueurs à moins de 60 millions"],
                           [{"intent": "similar", "players": [{"name": "Pedri"}]},
                            {"intent": "refine", "filters": {"max_budget_eur": 59999999}}])
        self.assertFalse(app.exception)
        original = app.session_state.turns[1]
        turn = app.session_state.turns[3]
        reference = turn["reference_id"]
        self.assertNotIn(reference, turn["players"]["ID"].tolist())
        self.assertIn(reference, turn["radar"].index)
        self.assertEqual(turn["players"].iloc[0]["Joueur"], "Vitinha")
        self.assertTrue(any("poste de référence" in m.value for m in app.chat_message[3].markdown))
        cards = [m.value for m in app.chat_message[3].markdown if "class='scout-card'" in m.value]
        self.assertTrue(all("Similarité avec Pedri" in card and "Notes des attributs EA FC" in card for card in cards))
        self.assertTrue(all("class='scout-reference'>Pedri " in card and "réf." not in card for card in cards))
        self.assertTrue(all("scout-quality-priority" not in card and "Repères du poste" not in card for card in cards))
        app.segmented_control[1].set_value("Radar").run()
        self.assertFalse(app.exception)
        self.assertIn(reference, app.multiselect[0].value)
        self.assertEqual(app.session_state.state["last_ids"], turn["players"]["ID"].tolist())
        self.assertTrue(app.session_state.turns[1]["players"].equals(original["players"]))

    def test_comparison_displays_two_players(self):
        app = self.run_app(["Compare Hiroki Ito et William Saliba sur les passes longues et la finition"],
                           [{"intent": "compare", "players": [{"name": "Hiroki Ito"}, {"name": "William Saliba"}]}])
        self.assertFalse(app.exception)
        self.assertEqual(list(app.table[0].value.columns), ["Hiroki Ito", "William Saliba"])
        self.assertIn("Passes longues", app.table[0].value.index)
        self.assertIn("Finition", app.table[0].value.index)

    def test_tactical_answer_keeps_sources_and_history(self):
        app = self.run_app(["Bonjour", "Comment jouer un pressing haut ?"], [])
        self.assertFalse(app.exception)
        #welcome message is replaced by two user and two assistant turns
        self.assertEqual(len(app.chat_message), 4)
        self.assertEqual([expander.label for expander in app.main.expander], ["Sources"])
        self.assertIn("T22", app.session_state.state["tactical_sources"][0]["id"])

    def test_new_conversation_clears_the_history(self):
        app = self.run_app(["Bonjour"], [])
        app.sidebar.button[0].click().run()
        self.assertEqual(app.session_state.turns, [])
        self.assertIsNone(app.session_state.state["search"])


if __name__ == "__main__":
    unittest.main()
