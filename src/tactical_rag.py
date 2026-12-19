"""Build and query our local tactical knowledge base."""

import csv
import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS_PATH = ROOT / "data/tactical/cards.tsv"
INDEX_PATH = ROOT / "models/tactical_chroma"
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
BASELINE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BASELINE_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MIN_SIMILARITY = 0.80
LEXICAL_WEIGHT = 0.25


def load_cards(path=CARDS_PATH):
    with Path(path).open(encoding="utf-8", newline="") as file:
        cards = list(csv.DictReader(file, delimiter="\t"))
    required = ("id", "title", "category", "position", "system", "source", "url",
                "text", "review_status")
    if not cards:
        raise ValueError("The tactical corpus is empty.")
    for card in cards:
        if any(not card.get(field, "").strip() for field in required):
            raise ValueError("Missing card metadata or text.")
        if not card["url"].startswith("https://"):
            raise ValueError("Invalid source URL.")
        if card["review_status"] not in ("proposed_ai", "approved_human"):
            raise ValueError("Unknown review status.")
    for field in ("id", "title", "text"):
        if len({card[field].strip().casefold() for card in cards}) != len(cards):
            raise ValueError(f"Duplicate tactical card {field}.")
    return cards


@lru_cache(maxsize=1)
def load_model(model_name=MODEL_NAME, revision=MODEL_REVISION):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, revision=revision, device="cpu",
                               cache_folder=str(ROOT / "models/embeddings"))


def build_index(model, cards, client, model_name=MODEL_NAME, revision=MODEL_REVISION):
    """Reuse an index only when its corpus and model are identical."""
    digest = hashlib.sha256(repr((model_name, revision, cards)).encode("utf-8")).hexdigest()
    collection = client.get_or_create_collection(
        name="tactical_" + digest[:20], embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"model": model_name, "revision": revision, "corpus_sha256": digest},
    )
    documents = [card["title"] + ". " + card["text"] for card in cards]
    inputs = ["passage: " + document for document in documents] if model_name == MODEL_NAME else documents
    ids = [card["id"] for card in cards]
    #check that the complete passage fits the embedding model
    for document in inputs:
        if len(model.tokenizer.encode(document)) > model.max_seq_length:
            raise ValueError("A tactical passage exceeds the model's token limit.")
    if collection.count() != len(cards) or set(collection.get()["ids"]) != set(ids):
        embeddings = model.encode(inputs, normalize_embeddings=True)
        metadata = [{key: value for key, value in card.items() if key not in ("id", "text")}
                    for card in cards]
        collection.upsert(ids=ids, documents=documents, embeddings=embeddings.tolist(),
                          metadatas=metadata)
    return collection


@lru_cache(maxsize=1)
def load_index(model_name=MODEL_NAME, revision=MODEL_REVISION):
    import chromadb

    client = chromadb.PersistentClient(path=str(INDEX_PATH))
    return build_index(load_model(model_name, revision), load_cards(), client, model_name, revision)


def retrieve(query, top_k=3, min_similarity=MIN_SIMILARITY, *,
             model=None, collection=None, lexical_weight=LEXICAL_WEIGHT):
    """Return passages with source metadata and cosine similarity; [] means no match."""
    if not query.strip():
        return []
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if not -1 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between -1 and 1.")
    if not 0 <= lexical_weight <= 1:
        raise ValueError("lexical_weight must be between 0 and 1.")
    if collection is None:
        collection = load_index()
    if model is None:
        model = load_model(collection.metadata["model"], collection.metadata["revision"])
    if collection.count() == 0:
        return []
    query_input = "query: " + query if collection.metadata["model"] == MODEL_NAME else query
    embedding = model.encode([query_input], normalize_embeddings=True)
    results = collection.query(query_embeddings=embedding.tolist(),
                               n_results=collection.count(),
                               include=["documents", "metadatas", "distances"])
    passages = []
    documents = results["documents"][0]
    similarities = [1 - distance for distance in results["distances"][0]]
    scores = similarities
    if lexical_weight:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        #combine dense and character n-gram cosine scores on the same scale
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode")
        document_vectors = vectorizer.fit_transform(documents)
        lexical = cosine_similarity(vectorizer.transform([query]), document_vectors)[0]
        dense = np.array(similarities)
        dense_scaled = (dense - dense.min()) / (dense.max() - dense.min() or 1)
        lexical_scaled = lexical / (lexical.max() or 1)
        scores = (1 - lexical_weight) * dense_scaled + lexical_weight * lexical_scaled
    for card_id, document, metadata, distance, score in zip(
        results["ids"][0], documents, results["metadatas"][0], results["distances"][0], scores
    ):
        similarity = 1 - distance
        if similarity >= min_similarity:
            passages.append({"id": card_id, "passage": document, "similarity": similarity,
                             "distance": distance, "ranking_score": float(score), **metadata})
    passages.sort(key=lambda passage: passage["ranking_score"], reverse=True)
    return passages[:top_k]


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    args = parser.parse_args()
    print(f"Indexed passages: {load_index().count()}")
    if args.query:
        print(json.dumps(retrieve(args.query), ensure_ascii=False, indent=2))
