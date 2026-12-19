"""Evaluate tactical retrieval on our annotated coach questions."""

import csv
import hashlib
import json
from statistics import mean

from src.tactical_rag import (
    ROOT, MODEL_NAME, MODEL_REVISION, BASELINE_MODEL, BASELINE_REVISION,
    MIN_SIMILARITY, LEXICAL_WEIGHT, load_cards, load_index, load_model, retrieve,
)

QUESTIONS_PATH = ROOT / "data/tactical/questions.tsv"
RESULTS_PATH = ROOT / "results/tactical_retrieval.json"


def load_questions():
    with QUESTIONS_PATH.open(encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file, delimiter="\t"))
    valid_ids = {card["id"] for card in load_cards()}
    if len({question["id"] for question in questions}) != len(questions):
        raise ValueError("Duplicate question ID.")
    if len({question["question"].strip().casefold() for question in questions}) != len(questions):
        raise ValueError("Duplicate evaluation question.")
    for question in questions:
        if question["type"] not in ("answerable", "ambiguous", "out_of_scope"):
            raise ValueError("Unknown question type.")
        if question["review_status"] not in ("proposed_ai", "approved_human"):
            raise ValueError("Unknown question review status.")
        expected = set(filter(None, question["expected_ids"].split(";")))
        if not expected <= valid_ids:
            raise ValueError("Unknown expected card ID.")
        if bool(expected) != (question["type"] == "answerable"):
            raise ValueError("Inconsistent question annotation.")
    return questions


def evaluate(min_similarity=MIN_SIMILARITY, model_name=MODEL_NAME, revision=MODEL_REVISION,
             lexical_weight=LEXICAL_WEIGHT):
    collection = load_index(model_name, revision)
    model = load_model(model_name, revision)
    rows = []
    for question in load_questions():
        expected = set(filter(None, question["expected_ids"].split(";")))
        ranked = retrieve(question["question"], collection.count(), -1, model=model,
                          collection=collection, lexical_weight=lexical_weight)
        raw = ranked[:3]
        accepted = [passage for passage in ranked if passage["similarity"] >= min_similarity][:3]
        row = dict(question)
        row["ranked"] = [{"id": passage["id"], "similarity": passage["similarity"],
                          "ranking_score": passage["ranking_score"]}
                         for passage in raw]
        row["accepted_ids"] = [passage["id"] for passage in accepted]
        if expected:
            raw_ids = {passage["id"] for passage in raw}
            row["recall_at_3"] = len(expected & raw_ids) / len(expected)
            row["filtered_recall_at_3"] = len(expected & set(row["accepted_ids"])) / len(expected)
            row["first_relevant"] = bool(raw and raw[0]["id"] in expected)
        rows.append(row)

    answerable = [row for row in rows if row["type"] == "answerable"]
    outside = [row for row in rows if row["type"] == "out_of_scope"]
    ambiguous = [row for row in rows if row["type"] == "ambiguous"]
    summary = {
        "model": model_name,
        "revision": revision,
        "corpus_sha256": collection.metadata["corpus_sha256"],
        "questions_sha256": hashlib.sha256(QUESTIONS_PATH.read_bytes()).hexdigest(),
        "human_approved_cards": sum(card["review_status"] == "approved_human" for card in load_cards()),
        "answerable_count": len(answerable),
        "recall_at_3": mean(row["recall_at_3"] for row in answerable),
        "filtered_recall_at_3": mean(row["filtered_recall_at_3"] for row in answerable),
        "top_1_accuracy": mean(row["first_relevant"] for row in answerable),
        "out_of_scope_rejected": sum(not row["accepted_ids"] for row in outside),
        "out_of_scope_count": len(outside),
        "ambiguous_rejected": sum(not row["accepted_ids"] for row in ambiguous),
        "ambiguous_count": len(ambiguous),
        "human_approved_questions": sum(row["review_status"] == "approved_human" for row in rows),
        "threshold": min_similarity,
        "lexical_weight": lexical_weight,
    }
    return {"summary": summary, "questions": rows}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minilm", action="store_true", help="Evaluate our initial embedding model.")
    parser.add_argument("--dense", action="store_true", help="Evaluate E5 cosine retrieval alone.")
    args = parser.parse_args()
    if args.minilm:
        result = evaluate(0.35, BASELINE_MODEL, BASELINE_REVISION, 0)
        output = ROOT / "results/tactical_minilm.json"
    elif args.dense:
        result = evaluate(0.75, MODEL_NAME, MODEL_REVISION, 0)
        output = ROOT / "results/tactical_e5_dense.json"
    else:
        result = evaluate()
        output = RESULTS_PATH
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
