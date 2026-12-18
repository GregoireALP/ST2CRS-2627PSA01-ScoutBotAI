import unittest

import numpy as np
import pandas as pd

from src.archetypes import GROUPS, build_archetypes, fit_groups, get_archetypes, load_archetypes
from src.criteria_schema import CriteriaRequest
from src.recommender import load_players, recommend_players


class TestArchetypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.players = load_players()
        cls.archetypes = load_archetypes()
        #refit a shuffled catalogue to check reproducibility and independence of row order
        cls.results = fit_groups(cls.players.sample(frac=1, random_state=17))

    def test_catalogue_coverage_and_probabilities(self):
        table = self.archetypes
        self.assertEqual(set(table["player_id"]), set(self.players["player_id"]))
        self.assertFalse(table.isna().any().any())
        self.assertFalse(table.duplicated(["player_id", "cluster"]).any())
        self.assertTrue(table["probability"].between(0, 1).all())
        grouped = table.groupby("player_id")
        np.testing.assert_allclose(grouped["probability"].sum(), 1, atol=1e-12, rtol=0)
        self.assertTrue((grouped["is_primary"].sum() == 1).all())
        primary = table[table["is_primary"]].set_index("player_id")
        np.testing.assert_allclose(primary["probability"].sort_index(), grouped["probability"].max())

    def test_groups_and_model_selection(self):
        table = self.archetypes.merge(self.players[["player_id", "Position"]], on="player_id")
        for group, result in self.results.items():
            rows = table[table["position_group"] == group]
            self.assertTrue(rows["Position"].isin(GROUPS[group]).all())
            model = result["model"]
            self.assertTrue(model.converged_)
            self.assertTrue((rows.groupby("player_id").size() == model.n_components).all())
            self.assertGreaterEqual(rows[rows["is_primary"]].groupby("cluster").size().min(), 10)
            candidates = result["candidates"]
            best_bic = candidates.loc[candidates["eligible"], "bic"].min()
            self.assertAlmostEqual(model.bic(result["scaled"]), best_bic, places=7)

    def test_reproducibility(self):
        repeated = build_archetypes(self.results)
        pd.testing.assert_frame_equal(repeated, self.archetypes, rtol=0, atol=1e-10)

    def test_wide_profiles_match_observed_styles(self):
        wide = self.archetypes[(self.archetypes["position_group"] == "Wide attackers") & self.archetypes["is_primary"]]
        counts = wide.groupby("archetype").size().to_dict()
        self.assertEqual(counts, {"Attack-oriented wide player": 93, "Defensive-support wide player": 44})
        ratings = wide.merge(self.players, on="player_id").groupby("archetype")[["Interceptions", "Standing Tackle", "Finishing"]].mean()
        attack = ratings.loc["Attack-oriented wide player"]
        support = ratings.loc["Defensive-support wide player"]
        self.assertGreater(support["Interceptions"], attack["Interceptions"])
        self.assertGreater(support["Standing Tackle"], attack["Standing Tackle"])
        self.assertGreater(attack["Finishing"], support["Finishing"])

    def test_lookup_from_recommender(self):
        request = CriteriaRequest.model_validate({"intent": "recommend", "filters": {"position": "CM"}})
        recommended = recommend_players(request, self.players)
        for player_id in recommended["player_id"]:
            profile = get_archetypes(player_id, self.archetypes)
            self.assertTrue(profile.iloc[0]["is_primary"])
            self.assertTrue(profile["probability"].is_monotonic_decreasing)
            self.assertEqual(set(profile["player_id"]), {player_id})
        with self.assertRaises(ValueError):
            get_archetypes(-1, self.archetypes)


if __name__ == "__main__":
    unittest.main()
