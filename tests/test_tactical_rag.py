import unittest
from unittest.mock import Mock

from src.evaluate_tactical_rag import load_questions, TEST_QUESTIONS_PATH, diagnose_losses
from src.tactical_rag import load_cards, load_search_terms, build_index, load_model, retrieve


class TestTacticalCorpus(unittest.TestCase):
    def test_cards_and_annotations(self):
        cards = load_cards()
        self.assertEqual(len(cards), 32)
        self.assertTrue(all("Points faibles" in card["text"] for card in cards if card["category"] == "Formation"))
        self.assertEqual(len(load_questions()), 38)
        self.assertEqual(set(load_search_terms(cards)), {card["id"] for card in cards})

    def test_independent_questions(self):
        development = load_questions()
        independent = load_questions(TEST_QUESTIONS_PATH)
        self.assertEqual(len(independent), 20)
        self.assertFalse({row["id"] for row in development} & {row["id"] for row in independent})
        self.assertFalse({row["question"].strip().casefold() for row in development} &
                         {row["question"].strip().casefold() for row in independent})

    def test_loss_stage_counts(self):
        result = {"summary": {}, "questions": [
            {"id": "Q", "ranked": [{"id": "T01"}, {"id": "T02"}],
             "accepted_ids": ["T01"]}
        ]}
        ranks = {"Q": {"T01": 1, "T02": 2, "T03": 3, "T04": 6}}
        counts = diagnose_losses(result, ranks, candidate_k=5)
        self.assertEqual(counts, {"returned": 1, "threshold": 1, "reranking": 1, "hybrid": 1})


class TestTacticalRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import chromadb

        cls.model = load_model()
        cls.client = chromadb.EphemeralClient()
        cls.cards = load_cards()
        cls.collection = build_index(cls.model, cls.cards, cls.client)

    def test_repeated_build_and_retrieval(self):
        other = build_index(self.model, self.cards, self.client)
        self.assertEqual(other.count(), len(self.cards))
        query = "Comment utiliser un faux neuf ?"
        first = retrieve(query, model=self.model, collection=self.collection)
        second = retrieve(query, model=self.model, collection=other)
        self.assertEqual(first, second)
        self.assertIn("T14", [passage["id"] for passage in first])
        for passage in first:
            card = next(card for card in self.cards if card["id"] == passage["id"])
            self.assertEqual(passage["url"], card["url"])
            self.assertIn(card["text"], passage["passage"])
            self.assertAlmostEqual(passage["similarity"], 1 - passage["distance"])
            self.assertIn("rerank_score", passage)
            self.assertNotIn("search_text", passage)
        rebuilt = build_index(self.model, list(reversed(self.cards)), self.client)
        third = retrieve(query, model=self.model, collection=rebuilt)
        self.assertEqual([item["id"] for item in first], [item["id"] for item in third])
        for original, repeated in zip(first, third):
            self.assertAlmostEqual(original["similarity"], repeated["similarity"], places=5)

    def test_empty_and_low_similarity(self):
        self.assertEqual(retrieve("   "), [])
        self.assertEqual(retrieve("recette de gâteau",
                                  model=self.model, collection=self.collection), [])
        with self.assertRaises(ValueError):
            retrieve("faux neuf", top_k=0, model=self.model, collection=self.collection)

    def test_reranker_preserves_shortlist(self):
        query = "Quel joueur peut jouer comme un arrière intérieur ?"
        candidates = retrieve(query, min_similarity=-1, model=self.model,
                              collection=self.collection, rerank=False)
        reranked = retrieve(query, min_similarity=-1, model=self.model,
                            collection=self.collection)
        self.assertEqual({p["id"] for p in candidates}, {p["id"] for p in reranked})
        self.assertIn("T06", [p["id"] for p in reranked])
        self.assertGreaterEqual(reranked[0]["rerank_score"], reranked[-1]["rerank_score"])

    def test_larger_candidate_pool_returns_at_most_three(self):
        query = "Comment utiliser un faux neuf ?"
        candidates = retrieve(query, top_k=5, min_similarity=-1, model=self.model,
                              collection=self.collection, rerank=False)
        reranked = retrieve(query, top_k=3, candidate_k=5, min_similarity=-1,
                            model=self.model, collection=self.collection)
        self.assertEqual(len(reranked), 3)
        self.assertTrue({p["id"] for p in reranked} <= {p["id"] for p in candidates})
        with self.assertRaises(ValueError):
            retrieve(query, top_k=3, candidate_k=2, model=self.model, collection=self.collection)

    def test_retry_abnormal_empty_index_response(self):
        collection = Mock(wraps=self.collection)
        collection.metadata = self.collection.metadata

        def query(**kwargs):
            if collection.query.call_count == 1:
                return {"ids": [[]]}
            return self.collection.query(**kwargs)

        collection.query.side_effect = query
        result = retrieve("Comment utiliser un faux neuf ?", model=self.model, collection=collection)
        self.assertIn("T14", [passage["id"] for passage in result])
        self.assertEqual(collection.query.call_count, 2)
