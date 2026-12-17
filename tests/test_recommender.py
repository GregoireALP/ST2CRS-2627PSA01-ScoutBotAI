import unittest

import numpy as np
import pandas as pd

from src.criteria_schema import CriteriaRequest, load_catalogue, validate_catalogue
from src.recommender import (
    GK_ATTRIBUTES,
    OUTFIELD_ATTRIBUTES,
    SUMMARY_ATTRIBUTES,
    can_play,
    compare_players,
    load_players,
    recommend_players,
    similar_players,
)


def make_player(player_id, name, position, alternatives=None, age=25, ovr=80, foot="Right", value=10_000_000,
                rating=70, styles=None, team="Club A", league="League A"):
    row = {
        "player_id": player_id, "Name": name, "Team": team, "League": league, "Position": position,
        "Alternative positions": alternatives, "Age": age, "OVR": ovr, "Preferred foot": foot,
        "market_value_ref_eur": value, "play style": styles,
    }
    for attribute in OUTFIELD_ATTRIBUTES + SUMMARY_ATTRIBUTES:
        row[attribute] = rating
    for attribute in GK_ATTRIBUTES:
        row[attribute] = rating if position == "GK" else np.nan
    return row


class TestRecommender(unittest.TestCase):
    def setUp(self):
        self.players = pd.DataFrame([
            make_player(1, "Main LB", "LB", ovr=80),
            make_player(2, "Alt LB", "CB", alternatives="LB, CB", ovr=80),
            make_player(3, "Old LB", "LB", age=34, ovr=85),
            make_player(4, "Unknown Value", "LB", value=np.nan, ovr=79),
            make_player(5, "Expensive LB", "LB", value=90_000_000, ovr=88),
            make_player(6, "Keeper", "GK", ovr=84),
            make_player(7, "Left LB", "LB", foot="Left", ovr=78, styles="Whipped Pass+, Anticipate"),
        ])

    def request(self, data):
        return CriteriaRequest.model_validate(data)

    def test_position_includes_alternative_positions(self):
        self.assertEqual(can_play(self.players, "LB").tolist(), [True, True, True, True, True, False, True])

    def test_filters_and_unknown_value_warning(self):
        request = self.request({"intent": "recommend",
                                "filters": {"position": "LB", "max_age": 30, "max_budget_eur": 20_000_000}})
        result = recommend_players(request, self.players, top_k=10)
        self.assertEqual(set(result["Name"]), {"Main LB", "Alt LB", "Unknown Value", "Left LB"})
        warnings = dict(zip(result["Name"], result["warning"]))
        self.assertEqual(warnings["Unknown Value"], "market value unknown")
        self.assertEqual(warnings["Main LB"], "")

    def test_main_position_wins_a_tie(self):
        request = self.request({"intent": "recommend", "filters": {"position": "LB", "max_age": 30}})
        result = recommend_players(request, self.players, top_k=10)
        names = result["Name"].tolist()
        self.assertLess(names.index("Main LB"), names.index("Alt LB"))

    def test_foot_filter_and_play_style_preference(self):
        request = self.request({"intent": "recommend", "filters": {"position": "LB", "foot": "Left"}})
        self.assertEqual(recommend_players(request, self.players)["Name"].tolist(), ["Left LB"])
        request = self.request({"intent": "recommend", "filters": {"position": "LB", "max_age": 30},
                                "preferences": {"play_styles": ["Whipped Pass"]}})
        self.assertEqual(recommend_players(request, self.players)["Name"].iloc[0], "Left LB")

    def test_no_result_returns_an_empty_table(self):
        request = self.request({"intent": "recommend", "filters": {"position": "ST"}})
        self.assertTrue(recommend_players(request, self.players).empty)

    def test_similar_excludes_reference_and_uses_its_position(self):
        players = self.players.copy()
        players.loc[players["Name"] == "Old LB", OUTFIELD_ATTRIBUTES] = 90
        players.loc[players["Name"] == "Main LB", "Finishing"] = 20
        request = self.request({"intent": "similar", "players": [{"name": "Main LB"}]})
        result = similar_players(request, 1, players, top_k=10)
        self.assertNotIn("Main LB", result["Name"].tolist())
        self.assertNotIn("Keeper", result["Name"].tolist())
        self.assertTrue(result["similarity"].is_monotonic_decreasing)

    def test_compare_keeps_the_requested_order(self):
        table = compare_players([6, 1], self.players)
        self.assertEqual(table.columns.tolist(), ["Keeper (Club A)", "Main LB (Club A)"])
        self.assertIn("GK Diving", table.index)


class TestRecommenderOnCatalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.players = load_players()
        cls.catalogue = load_catalogue()

    def test_recommend_respects_every_filter(self):
        data = {"intent": "recommend", "filters": {"position": "CB", "max_age": 26, "max_budget_eur": 35_000_000},
                "preferences": {"attributes": ["Jumping", "Heading Accuracy"]}}
        request, _ = validate_catalogue(CriteriaRequest.model_validate(data), self.catalogue)
        result = recommend_players(request, self.players, top_k=20)
        self.assertGreater(len(result), 0)
        self.assertTrue((result["Age"] <= 26).all())
        self.assertTrue((result["market_value_ref_eur"] <= 35_000_000).all())
        self.assertTrue(result["score"].is_monotonic_decreasing)

    def test_kaku_is_kept_with_a_warning_under_a_budget(self):
        data = {"intent": "recommend", "filters": {"position": "CAM", "max_budget_eur": 1_000_000}}
        request, _ = validate_catalogue(CriteriaRequest.model_validate(data), self.catalogue)
        result = recommend_players(request, self.players, top_k=50)
        kaku = result[result["Name"] == "Kaku"]
        self.assertEqual(kaku["warning"].tolist(), ["market value unknown"])

    def test_similar_goalkeeper_returns_goalkeepers(self):
        reference = int(self.players[self.players["Position"] == "GK"]["player_id"].iloc[0])
        request = CriteriaRequest.model_validate({"intent": "similar", "players": [{"name": "x"}]})
        result = similar_players(request, reference, self.players)
        self.assertEqual(set(result["Position"]), {"GK"})


if __name__ == "__main__":
    unittest.main()
