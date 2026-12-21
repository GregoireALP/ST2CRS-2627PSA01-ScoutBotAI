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
        self.assertEqual([tab.label for tab in app.tabs], ["Joueurs", "Terrain", "Radar", "Profils GMM"])
        #the radar compares the first two of the five players by default
        self.assertEqual(len(app.multiselect[0].value), 2)
        players = app.dataframe[0].value
        self.assertEqual(len(players), 5)
        self.assertTrue((players["Âge"] <= 24).all())
        sidebar = " ".join(item.value for item in app.sidebar.markdown)
        self.assertIn("Âge maximum", sidebar)
        self.assertIn("20 M€", sidebar)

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
