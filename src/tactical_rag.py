"""Build and query our local tactical knowledge base."""

import csv
import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS_PATH = ROOT / "data/tactical/cards.tsv"
TERMS_PATH = ROOT / "data/tactical/search_terms.tsv"
INDEX_PATH = ROOT / "models/tactical_chroma"
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
BASELINE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BASELINE_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MIN_SIMILARITY = 0.80
LEXICAL_WEIGHT = 0.35
RERANKER_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
EMBEDDINGS_PATH = ROOT / "models/embeddings"

POSITION_LABELS = {
    "GK": "gardien de but", "CB": "defenseur central",
    "LB": "arriere gauche", "RB": "arriere droit",
    "LWB": "piston gauche", "RWB": "piston droit",
    "CDM": "milieu defensif", "CM": "milieu central",
    "CAM": "milieu offensif", "LW": "ailier gauche", "RW": "ailier droit",
    "ST": "avant-centre buteur",
}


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


def load_search_terms(cards, path=TERMS_PATH):
    with Path(path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    terms = {row["id"]: row["terms"] for row in rows}
    if len(terms) != len(rows) or set(terms) != {card["id"] for card in cards}:
        raise ValueError("Search terms must match the tactical card IDs.")
    if any(not value.strip() for value in terms.values()):
        raise ValueError("Search terms cannot be empty.")
    return terms


def search_text(card, terms):
    """Combine the card with its searchable vocabulary."""
    positions = " ".join(POSITION_LABELS.get(code, "") for code in card["position"].split("/"))
    system = card["system"] if card["system"] != "tous" else ""
    metadata = " ".join([card["title"], card["role"], card["category"],
                         positions, system, terms])
    return metadata + ". " + card["text"]


def cached_snapshot(model_name, revision):
    """Find the existing pinned snapshot without making a network request."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(model_name, revision=revision, cache_dir=EMBEDDINGS_PATH,
                                 local_files_only=True)
    except LocalEntryNotFoundError:
        return None


@lru_cache(maxsize=1)
def load_model(model_name=MODEL_NAME, revision=MODEL_REVISION):
    from sentence_transformers import SentenceTransformer

    path = cached_snapshot(model_name, revision)
    if path and (Path(path) / "modules.json").is_file():
        try:
            return SentenceTransformer(path, device="cpu", local_files_only=True)
        except OSError:
            pass
    return SentenceTransformer(model_name, revision=revision, device="cpu",
                               cache_folder=str(EMBEDDINGS_PATH))


@lru_cache(maxsize=1)
def load_reranker():
    from sentence_transformers import CrossEncoder
    from torch import nn

    path = cached_snapshot(RERANKER_NAME, RERANKER_REVISION)
    options = {"device": "cpu", "max_length": 256, "activation_fn": nn.Identity()}
    if path:
        try:
            return CrossEncoder(path, local_files_only=True, **options)
        except OSError:
            pass
    return CrossEncoder(RERANKER_NAME, revision=RERANKER_REVISION,
                        cache_folder=str(EMBEDDINGS_PATH), **options)


def build_index(model, cards, client, model_name=MODEL_NAME, revision=MODEL_REVISION,
                enriched=True):
    """Reuse an index only when its corpus and model are identical."""
    documents = [card["title"] + ". " + card["text"] for card in cards]
    searchable = documents
    if enriched:
        terms = load_search_terms(cards)
        searchable = [search_text(card, terms[card["id"]]) for card in cards]
    digest = hashlib.sha256(repr((model_name, revision, cards, searchable)).encode("utf-8")).hexdigest()
    collection = client.get_or_create_collection(
        name="tactical_" + digest[:20], embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"model": model_name, "revision": revision, "corpus_sha256": digest,
                  "enriched": enriched},
    )
    inputs = ["passage: " + document for document in searchable] if model_name == MODEL_NAME else searchable
    ids = [card["id"] for card in cards]
    #check that the complete passage fits the embedding model
    for document in inputs:
        if len(model.tokenizer.encode(document)) > model.max_seq_length:
            raise ValueError("A tactical passage exceeds the model's token limit.")
    if collection.count() != len(cards) or set(collection.get()["ids"]) != set(ids):
        embeddings = model.encode(inputs, normalize_embeddings=True)
        metadata = [{key: value for key, value in card.items() if key not in ("id", "text")}
                    for card in cards]
        for item, content in zip(metadata, searchable):
            item["search_text"] = content
        collection.upsert(ids=ids, documents=documents, embeddings=embeddings.tolist(),
                          metadatas=metadata)
    return collection


@lru_cache(maxsize=2)
def load_index(model_name=MODEL_NAME, revision=MODEL_REVISION, enriched=True):
    import chromadb

    client = chromadb.PersistentClient(path=str(INDEX_PATH))
    return build_index(load_model(model_name, revision), load_cards(), client, model_name, revision,
                       enriched)


def retrieve(query, top_k=3, min_similarity=MIN_SIMILARITY, *,
             model=None, collection=None, lexical_weight=LEXICAL_WEIGHT,
             lexical_analyzer="word", rerank=True, candidate_k=None):
    """Return passages with source metadata and cosine similarity; [] means no match."""
    if not query.strip():
        return []
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if candidate_k is None:
        candidate_k = top_k
    if candidate_k < top_k:
        raise ValueError("candidate_k must be at least top_k.")
    if not -1 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between -1 and 1.")
    if not 0 <= lexical_weight <= 1:
        raise ValueError("lexical_weight must be between 0 and 1.")
    if lexical_analyzer not in ("word", "char_wb"):
        raise ValueError("Unknown lexical analyzer.")
    if collection is None:
        collection = load_index()
    if model is None:
        model = load_model(collection.metadata["model"], collection.metadata["revision"])
    count = collection.count()
    if count == 0:
        return []
    query_input = "query: " + query if collection.metadata["model"] == MODEL_NAME else query
    embedding = model.encode([query_input], normalize_embeddings=True)
    query_args = {"query_embeddings": embedding.tolist(), "n_results": count,
                  "include": ["documents", "metadatas", "distances"]}
    results = collection.query(**query_args)
    if not results["ids"][0]:
        #retry an abnormal empty response once with the same vector and settings
        results = collection.query(**query_args)
        if not results["ids"][0]:
            raise RuntimeError("The tactical index returned no candidates despite containing passages.")
    passages = []
    documents = results["documents"][0]
    metadata = results["metadatas"][0]
    searchable = [item["search_text"] for item in metadata]
    similarities = [1 - distance for distance in results["distances"][0]]
    scores = similarities
    if lexical_weight:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        #combine dense and lexical cosine scores on the same scale
        ngrams = (1, 2) if lexical_analyzer == "word" else (3, 5)
        vectorizer = TfidfVectorizer(analyzer=lexical_analyzer, ngram_range=ngrams,
                                     strip_accents="unicode")
        document_vectors = vectorizer.fit_transform(searchable)
        lexical = cosine_similarity(vectorizer.transform([query]), document_vectors)[0]
        dense = np.array(similarities)
        dense_scaled = (dense - dense.min()) / (dense.max() - dense.min() or 1)
        lexical_scaled = lexical / (lexical.max() or 1)
        scores = (1 - lexical_weight) * dense_scaled + lexical_weight * lexical_scaled
    for card_id, document, item, distance, score in zip(
        results["ids"][0], documents, metadata, results["distances"][0], scores
    ):
        similarity = 1 - distance
        passages.append({"id": card_id, "passage": document, "similarity": similarity,
                         "distance": distance, "ranking_score": float(score), **item})
    passages.sort(key=lambda passage: passage["ranking_score"], reverse=True)
    passages = passages[:candidate_k] if rerank else passages[:top_k]
    if rerank and passages:
        #jointly score the query and only the shortlisted passages
        pairs = [(query, passage["search_text"]) for passage in passages]
        logits = load_reranker().predict(pairs, show_progress_bar=False)
        for passage, logit in zip(passages, logits):
            passage["rerank_score"] = float(logit)
        passages.sort(key=lambda passage: passage["rerank_score"], reverse=True)
    passages = passages[:top_k]
    for passage in passages:
        del passage["search_text"]
    return [passage for passage in passages if passage["similarity"] >= min_similarity]


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    args = parser.parse_args()
    print(f"Indexed passages: {load_index().count()}")
    if args.query:
        print(json.dumps(retrieve(args.query), ensure_ascii=False, indent=2))
