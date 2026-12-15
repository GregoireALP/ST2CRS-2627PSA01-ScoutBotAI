import json
import unittest

import pandas as pd
from pydantic import ValidationError

from src.criteria_schema import (
    ClarificationNeeded,
    CriteriaRequest,
    PlayerReference,
    add_comparison_player,
    matches_play_style,
    missing_information,
    tactical_query,
    update_search,
    validate_catalogue,
)


class TestRequestSchema(unittest.TestCase):
    def test_strict_valid_request(self):
        request = CriteriaRequest.model_validate_json(
            '{"intent":"recommend","filters":{"position":"RB","min_age":25,"max_age":25,"max_budget_eur":0},'
            '"preferences":{"foot":"Left","attributes":["PAC"],"tactical_role":"latéral offensif"}}'
        )
        self.assertEqual(request.filters.max_budget_eur, 0)
        self.assertEqual(request.filters.min_age, request.filters.max_age)
        self.assertEqual(request.preferences.attributes, ["PAC"])
        self.assertIsNone(request.filters.foot)

    def test_omitted_fields_and_explicit_null(self):
        request = CriteriaRequest.model_validate_json('{"intent":"refine","filters":{"max_budget_eur":null}}')
        self.assertEqual(request.model_dump(exclude_unset=True), {
            "intent": "refine", "filters": {"max_budget_eur": None},
        })
        self.assertEqual(set(CriteriaRequest.model_json_schema()["properties"]), {
            "intent", "filters", "preferences", "players", "clarify",
        })

    def test_invalid_structure(self):
        examples = [
            '{"intent":"recommend"',
            '{"intent":"recommend","rank":1}',
            '{"intent":"draft"}',
            '{"intent":"recommend","filters":{"unknown":4}}',
            '{"intent":"recommend","preferences":{"unknown":4}}',
            '{"intent":"similar","players":[{"name":"Rodri","player_id":1}]}',
            '{"intent":"similar","players":[{"name":"   "}]}',
            '{"intent":"recommend","filters":{"max_age":"25"}}',
            '{"intent":"recommend","filters":{"max_age":25.0}}',
            '{"intent":"recommend","filters":{"max_budget_eur":true}}',
            '{"intent":"recommend","filters":{"max_budget_eur":-1}}',
            '{"intent":"recommend","filters":{"min_age":0}}',
            '{"intent":"recommend","filters":{"min_age":26,"max_age":25}}',
            '{"intent":"recommend","filters":{"position":"RWB"}}',
            '{"intent":"recommend","filters":{"foot":"both"}}',
            '{"intent":"recommend","filters":{"club":" "}}',
            '{"intent":"recommend","filters":null}',
            '{"intent":"recommend","filters":{"max_budget_eur":null}}',
            '{"intent":"similar","players":[{"name":"Rodri"},{"name":"Rice"}]}',
            '{"intent":"compare","players":[{"name":"A"},{"name":"B"},{"name":"C"}]}',
            '{"intent":"compare","filters":{"position":"CB"}}',
            '{"intent":"out_of_scope","filters":{}}',
            '{"intent":"tactical_advice","query":"texte inventé"}',
            '{"intent":"refine","filters":{"max_age":22},"clarify":"filters.max_age"}',
            '{"intent":"recommend","filters":{"foot":"Right"},"preferences":{"foot":"Left"}}',
            '{"intent":"recommend","filters":{"position":"CB"},"preferences":{"attributes":["GK Diving"]}}',
        ]
        for example in examples:
            with self.subTest(example=example), self.assertRaises(ValidationError):
                CriteriaRequest.model_validate_json(example)

    def test_empty_and_duplicate_lists_are_rejected(self):
        for key, value in [
            ("players", []),
            ("preferences", {"attributes": []}),
            ("preferences", {"play_styles": []}),
            ("preferences", {"attributes": ["PAC", "PAC"]}),
            ("preferences", {"attributes": ["goals"]}),
            ("preferences", {"play_styles": ["Rapid", "rapid"]}),
            ("preferences", {"play_styles": ["Rapid", "Rapid+"]}),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValidationError):
                CriteriaRequest.model_validate_json(json.dumps({"intent": "refine", key: value}))


class TestCatalogue(unittest.TestCase):
    def setUp(self):
        self.catalogue = pd.DataFrame([
            (357565, "Rodri", "Manchester City", "Premier League", "Tiki Taka+, Aerial"),
            (630995, "Rodri", "Real Betis", "LALIGA EA SPORTS", "Flair, Technical"),
            (357662, "Declan Rice", "Arsenal", "Premier League", "Intercept"),
            (371998, "Vini Jr.", "Real Madrid", "LALIGA EA SPORTS", "Quick Step, Rapid+"),
            (900, "Sample Player", "Paris SG", "Ligue 1 McDonald's", None),
        ], columns=["player_id", "Name", "Team", "League", "play style"])

    def test_resolves_homonym_with_club(self):
        request = CriteriaRequest(intent="similar", players=[{"name": "Rodri", "club": "Real Betis"}])
        _, player_ids = validate_catalogue(request, self.catalogue)
        self.assertEqual(player_ids, [630995])

    def test_homonym_without_club_and_unknown_players_require_clarification(self):
        for reference in [{"name": "Rodri"}, {"name": "Unknown"}, {"name": "Rodri", "club": "Arsenal"}]:
            request = CriteriaRequest(intent="similar", players=[reference])
            with self.subTest(reference=reference), self.assertRaises(ClarificationNeeded) as error:
                validate_catalogue(request, self.catalogue)
            self.assertEqual(error.exception.field, "players")

    def test_comparison_checks_resolved_id_uniqueness(self):
        request = CriteriaRequest(intent="compare", players=[{"name": "Vini Jr."}, {"name": "Vinícius Junior"}])
        with self.assertRaisesRegex(ClarificationNeeded, "different players"):
            validate_catalogue(request, self.catalogue)

    def test_partial_comparison_can_keep_first_player(self):
        draft = CriteriaRequest(intent="compare", players=[{"name": "Declan Rice"}])
        self.assertEqual(missing_information(draft), "players")
        with self.assertRaises(ClarificationNeeded):
            validate_catalogue(draft, self.catalogue)
        filled = add_comparison_player(draft, PlayerReference(name="Rodri", club="Manchester City"))
        self.assertEqual(len(draft.players), 1)
        _, ids = validate_catalogue(filled, self.catalogue)
        self.assertEqual(ids, [357662, 357565])

    def test_canonical_labels_and_style(self):
        request = CriteriaRequest(intent="recommend", filters={"club": "PSG", "league": "Ligue 1"},
                                  preferences={"play_styles": ["rapid"]})
        checked, ids = validate_catalogue(request, self.catalogue)
        self.assertEqual(checked.filters.club, "Paris SG")
        self.assertEqual(checked.filters.league, "Ligue 1 McDonald's")
        self.assertEqual(checked.preferences.play_styles, ["Rapid"])
        self.assertEqual(request.filters.club, "PSG")
        self.assertEqual(ids, [])

    def test_unknown_styles_and_incompatible_club_league(self):
        requests = [
            CriteriaRequest(intent="recommend", preferences={"play_styles": ["Flair+"]}),
            CriteriaRequest(intent="recommend", filters={"club": "PSG", "league": "Premier League"}),
            CriteriaRequest(intent="recommend", filters={"club": "Unknown"}),
        ]
        for request in requests:
            with self.subTest(request=request), self.assertRaises(ClarificationNeeded):
                validate_catalogue(request, self.catalogue)
        prior = CriteriaRequest(intent="recommend", filters={"club": "PSG"})
        merged = update_search(prior, CriteriaRequest(intent="refine", filters={"league": "Premier League"}))
        with self.assertRaises(ClarificationNeeded):
            validate_catalogue(merged, self.catalogue)
        self.assertIsNone(prior.filters.league)

    def test_play_style_exact_and_improved_variant(self):
        self.assertTrue(matches_play_style("Rapid", "Quick Step, Rapid+"))
        self.assertTrue(matches_play_style("Rapid+", "Quick Step, Rapid+"))
        self.assertFalse(matches_play_style("Rapid+", "Rapid"))
        self.assertFalse(matches_play_style("Rapid", None))
        self.assertFalse(matches_play_style("Far", "Far Throw"))

    def test_valid_filters_do_not_require_candidates(self):
        request = CriteriaRequest(intent="recommend", filters={"position": "RB", "max_age": 1, "max_budget_eur": 0})
        checked, _ = validate_catalogue(request, self.catalogue)
        self.assertEqual(checked, request)
        self.assertIsNone(missing_information(request))
        self.assertEqual(missing_information(CriteriaRequest(intent="recommend")), "filters.position")
        self.assertEqual(missing_information(CriteriaRequest(intent="similar")), "players")
        role_only = CriteriaRequest(intent="recommend", preferences={"tactical_role": "sentinelle"})
        self.assertEqual(missing_information(role_only), "filters.position")


class TestSearchUpdate(unittest.TestCase):
    def setUp(self):
        self.active = CriteriaRequest(intent="recommend", filters={"position": "RB", "min_age": 18,
                                                                   "max_age": 25, "max_budget_eur": 30_000_000},
                                      preferences={"foot": "Left", "attributes": ["PAC", "Vision"]})

    def test_merge_individually_without_mutating_previous_search(self):
        turn = CriteriaRequest.model_validate_json(
            '{"intent":"refine","filters":{"max_age":22,"max_budget_eur":null},'
            '"preferences":{"attributes":["Short Passing"]}}'
        )
        updated = update_search(self.active, turn)
        self.assertEqual(updated.filters.model_dump(exclude_unset=True), {"position": "RB", "min_age": 18, "max_age": 22})
        self.assertEqual(updated.preferences.attributes, ["Short Passing"])
        self.assertEqual(updated.preferences.foot, "Left")
        self.assertEqual(self.active.filters.max_budget_eur, 30_000_000)
        self.assertEqual(self.active.preferences.attributes, ["PAC", "Vision"])

    def test_explicit_null_removes_list_preference(self):
        turn = CriteriaRequest(intent="refine", preferences={"attributes": None})
        updated = update_search(self.active, turn)
        self.assertEqual(updated.preferences.model_dump(exclude_unset=True), {"foot": "Left"})

    def test_contradiction_after_merge(self):
        turn = CriteriaRequest(intent="refine", filters={"max_age": 17})
        with self.assertRaisesRegex(ValidationError, "min_age must not exceed max_age"):
            update_search(self.active, turn)
        self.assertEqual(self.active.filters.max_age, 25)

    def test_refine_without_search_or_with_missing_target(self):
        turn = CriteriaRequest(intent="refine", filters={"max_age": 22})
        with self.assertRaises(ClarificationNeeded) as error:
            update_search(None, turn)
        self.assertEqual(error.exception.field, "search")
        turn = CriteriaRequest(intent="refine", clarify="filters.max_age")
        with self.assertRaises(ClarificationNeeded) as error:
            update_search(self.active, turn)
        self.assertEqual(error.exception.field, "filters.max_age")

    def test_new_search_starts_fresh(self):
        turn = CriteriaRequest(intent="recommend", filters={"position": "CB"})
        updated = update_search(self.active, turn)
        self.assertEqual(updated.filters.model_dump(exclude_unset=True), {"position": "CB"})
        self.assertEqual(updated.preferences.model_dump(exclude_unset=True), {})

    def test_can_replace_or_remove_similarity_reference(self):
        active = CriteriaRequest(intent="similar", players=[{"name": "Rodri", "club": "Manchester City"}],
                                 filters={"position": "CDM"})
        updated = update_search(active, CriteriaRequest(intent="refine", players=[{"name": "Declan Rice"}]))
        self.assertEqual(updated.players[0].name, "Declan Rice")
        updated = update_search(updated, CriteriaRequest(intent="refine", players=None))
        self.assertEqual(updated.intent, "recommend")
        self.assertEqual(updated.filters.position, "CDM")
        self.assertNotIn("players", updated.model_dump(exclude_unset=True))

    def test_other_turns_preserve_search_and_tactical_text(self):
        text = "  Comment améliorer mon pressing ?\n"
        for intent in ("out_of_scope", "tactical_advice", "compare"):
            turn = CriteriaRequest(intent=intent)
            with self.subTest(intent=intent):
                self.assertIs(update_search(self.active, turn), self.active)
                expected_query = text if intent == "tactical_advice" else None
                self.assertEqual(tactical_query(turn, text), expected_query)
