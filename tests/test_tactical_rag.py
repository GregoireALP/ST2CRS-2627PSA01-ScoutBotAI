import unittest

from src.evaluate_tactical_rag import load_questions
from src.tactical_rag import load_cards, build_index, load_model, retrieve


class TestTacticalCorpus(unittest.TestCase):
    def test_cards_and_annotations(self):
        cards = load_cards()
        self.assertEqual(len(cards), 30)
        self.assertEqual(len(load_questions()), 38)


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
