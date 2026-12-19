"""Evaluate tactical retrieval on our annotated coach questions."""

import csv
import hashlib
import json
from statistics import mean
from time import perf_counter

from src.tactical_rag import (
    ROOT, MODEL_NAME, MODEL_REVISION, BASELINE_MODEL, BASELINE_REVISION,
    MIN_SIMILARITY, LEXICAL_WEIGHT, RERANKER_NAME, RERANKER_REVISION,
    load_cards, load_index, load_model, retrieve,
)

QUESTIONS_PATH = ROOT / "data/tactical/questions.tsv"
RESULTS_PATH = ROOT / "results/tactical_retrieval_v2.json"
TEST_QUESTIONS_PATH = ROOT / "data/tactical/test_questions.tsv"
TEST_RESULTS_PATH = ROOT / "results/tactical_test_v2.json"
SHORTLIST_RESULTS_PATH = ROOT / "results/tactical_shortlist_comparison.json"


def load_questions(path=QUESTIONS_PATH):
    with path.open(encoding="utf-8", newline="") as file:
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
             lexical_weight=LEXICAL_WEIGHT, enriched=True, lexical_analyzer="word", rerank=True,
             questions_path=QUESTIONS_PATH, candidate_k=3, fuse_scores=False):
    #read and fingerprint annotations before loading the retrieval models
    questions_sha256 = hashlib.sha256(questions_path.read_bytes()).hexdigest()
    questions = load_questions(questions_path)
    if questions_path == TEST_QUESTIONS_PATH:
        development = load_questions()
        if len(questions) != 20:
            raise ValueError("The independent test must contain 20 questions.")
        if {row["id"] for row in questions} & {row["id"] for row in development}:
            raise ValueError("Test and development IDs overlap.")
        if {row["question"].strip().casefold() for row in questions} & {
            row["question"].strip().casefold() for row in development
        }:
            raise ValueError("Test and development questions overlap.")
    collection = load_index(model_name, revision, enriched)
    model = load_model(model_name, revision)
    rows = []
    elapsed = []
    for question in questions:
        expected = set(filter(None, question["expected_ids"].split(";")))
        start = perf_counter()
        output_count = candidate_k if fuse_scores else 3
        raw = retrieve(question["question"], output_count, -1, model=model,
                       collection=collection, lexical_weight=lexical_weight,
                       lexical_analyzer=lexical_analyzer, rerank=rerank, candidate_k=candidate_k)
        if fuse_scores:
            #give both rankings equal weight within the candidate pool
            hybrid = [passage["ranking_score"] for passage in raw]
            logits = [passage["rerank_score"] for passage in raw]
            for passage in raw:
                hybrid_scaled = (passage["ranking_score"] - min(hybrid)) / (max(hybrid) - min(hybrid) or 1)
                cross_scaled = (passage["rerank_score"] - min(logits)) / (max(logits) - min(logits) or 1)
                passage["fusion_score"] = (hybrid_scaled + cross_scaled) / 2
            raw.sort(key=lambda passage: passage["fusion_score"], reverse=True)
            raw = raw[:3]
        elapsed.append(perf_counter() - start)
        accepted = [passage for passage in raw if passage["similarity"] >= min_similarity]
        row = dict(question)
        row["retrieval_seconds"] = elapsed[-1]
        row["ranked"] = [{"id": passage["id"], "similarity": passage["similarity"],
                          "ranking_score": passage["ranking_score"]}
                         for passage in raw]
        if rerank:
            for item, passage in zip(row["ranked"], raw):
                item["rerank_score"] = passage["rerank_score"]
                if fuse_scores:
                    item["fusion_score"] = passage["fusion_score"]
        row["accepted_ids"] = [passage["id"] for passage in accepted]
        if expected:
            raw_ids = {passage["id"] for passage in raw}
            row["recall_at_3"] = len(expected & raw_ids) / len(expected)
            row["filtered_recall_at_3"] = len(expected & set(row["accepted_ids"])) / len(expected)
            row["first_relevant"] = bool(raw and raw[0]["id"] in expected)
            row["filtered_first_relevant"] = bool(accepted and accepted[0]["id"] in expected)
        rows.append(row)

    answerable = [row for row in rows if row["type"] == "answerable"]
    outside = [row for row in rows if row["type"] == "out_of_scope"]
    ambiguous = [row for row in rows if row["type"] == "ambiguous"]
    if hashlib.sha256(questions_path.read_bytes()).hexdigest() != questions_sha256:
        raise ValueError("Question annotations changed during evaluation.")
    summary = {
        "model": model_name,
        "revision": revision,
        "corpus_sha256": collection.metadata["corpus_sha256"],
        "questions_sha256": questions_sha256,
        "question_count": len(questions),
        "human_approved_cards": sum(card["review_status"] == "approved_human" for card in load_cards()),
        "answerable_count": len(answerable),
        "recall_at_3": mean(row["recall_at_3"] for row in answerable),
        "filtered_recall_at_3": mean(row["filtered_recall_at_3"] for row in answerable),
        "top_1_accuracy": mean(row["first_relevant"] for row in answerable),
        "filtered_top_1_accuracy": mean(row["filtered_first_relevant"] for row in answerable),
        "out_of_scope_rejected": sum(not row["accepted_ids"] for row in outside),
        "out_of_scope_count": len(outside),
        "ambiguous_rejected": sum(not row["accepted_ids"] for row in ambiguous),
        "ambiguous_count": len(ambiguous),
        "human_approved_questions": sum(row["review_status"] == "approved_human" for row in rows),
        "threshold": min_similarity,
        "lexical_weight": lexical_weight,
        "lexical_analyzer": lexical_analyzer,
        "candidate_k": candidate_k,
        "fuse_scores": fuse_scores,
        "enriched": enriched,
        "reranker": RERANKER_NAME if rerank else None,
        "reranker_revision": RERANKER_REVISION if rerank else None,
        "first_query_seconds": elapsed[0],
        "mean_seconds_per_query": mean(elapsed),
        "mean_seconds_per_query_after_first": mean(elapsed[1:]),
    }
    return {"summary": summary, "questions": rows}


def hybrid_diagnostics(questions_path):
    """Find the initial hybrid rank of each expected card."""
    collection = load_index(MODEL_NAME, MODEL_REVISION, True)
    model = load_model(MODEL_NAME, MODEL_REVISION)
    diagnostics = {}
    for question in load_questions(questions_path):
        expected = list(filter(None, question["expected_ids"].split(";")))
        if not expected:
            continue
        ranked = retrieve(question["question"], collection.count(), -1, model=model,
                          collection=collection, rerank=False)
        ranks = {passage["id"]: index for index, passage in enumerate(ranked, start=1)}
        diagnostics[question["id"]] = {card_id: ranks[card_id] for card_id in expected}
    return diagnostics


def diagnose_losses(result, hybrid_ranks, candidate_k):
    """Count the first stage where each expected card is lost."""
    counts = {"hybrid": 0, "reranking": 0, "threshold": 0, "returned": 0}
    for row in result["questions"]:
        ranks = hybrid_ranks.get(row["id"], {})
        row["expected_hybrid_ranks"] = ranks
        losses = {}
        raw_ids = {passage["id"] for passage in row["ranked"]}
        for card_id, rank in ranks.items():
            if rank > candidate_k:
                stage = "hybrid"
            elif card_id not in raw_ids:
                stage = "reranking"
            elif card_id not in row["accepted_ids"]:
                stage = "threshold"
            else:
                stage = "returned"
            counts[stage] += 1
            losses[card_id] = stage
        row["expected_card_outcomes"] = losses
    result["summary"]["expected_card_outcomes"] = counts
    return counts


def compare_shortlists():
    """Compare final top-three rankings with larger cross-encoder inputs."""
    hybrid_ranks = hybrid_diagnostics(QUESTIONS_PATH)
    sizes = [3, 5, 8]
    if any(8 < rank <= 10 for ranks in hybrid_ranks.values() for rank in ranks.values()):
        sizes.append(10)

    variants = []
    for size in sizes:
        result = evaluate(candidate_k=size)
        diagnose_losses(result, hybrid_ranks, size)
        variants.append(result)
        print(json.dumps(result["summary"], indent=2), flush=True)

    #the larger shortlist may lose relevant cards during cross-encoder ranking
    result = evaluate(candidate_k=5, fuse_scores=True)
    diagnose_losses(result, hybrid_ranks, 5)
    variants.append(result)
    print(json.dumps(result["summary"], indent=2), flush=True)

    #the exposed historical test is used for diagnosis only
    history = json.loads(TEST_RESULTS_PATH.read_text(encoding="utf-8"))
    historical_ranks = hybrid_diagnostics(TEST_QUESTIONS_PATH)
    historical_counts = diagnose_losses(history, historical_ranks, 3)
    return {"variants": variants,
            "historical_test_diagnostics": {"hybrid_ranks": historical_ranks,
                                            "expected_card_outcomes": historical_counts,
                                            "questions": [{"id": row["id"],
                                                           "expected_card_outcomes": row["expected_card_outcomes"]}
                                                          for row in history["questions"]]}}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--minilm", action="store_true", help="Evaluate our initial embedding model.")
    modes.add_argument("--dense", action="store_true", help="Evaluate E5 cosine retrieval alone.")
    modes.add_argument("--test", action="store_true", help="Replay the historical V2 test.")
    modes.add_argument("--shortlist", action="store_true", help="Compare candidate pool sizes on development.")
    args = parser.parse_args()
    if args.shortlist:
        comparison = compare_shortlists()
        SHORTLIST_RESULTS_PATH.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
        raise SystemExit(0)
    elif args.test:
        result = evaluate(questions_path=TEST_QUESTIONS_PATH)
        #preserve the first recorded test when replaying it
        if not TEST_RESULTS_PATH.exists():
            TEST_RESULTS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
        else:
            print("Historical test result preserved.")
    elif args.minilm:
        result = evaluate(0.35, BASELINE_MODEL, BASELINE_REVISION, 0, False, rerank=False)
    elif args.dense:
        result = evaluate(0.75, MODEL_NAME, MODEL_REVISION, 0, False, rerank=False)
    else:
        #use the same development questions for each variant
        comparison = {
            "enriched_dense": evaluate(lexical_weight=0, rerank=False)["summary"],
            "enriched_character_tfidf": evaluate(lexical_weight=0.25, lexical_analyzer="char_wb",
                                                rerank=False)["summary"],
            "enriched_word_tfidf": evaluate(rerank=False)["summary"],
        }
        result = evaluate()
        result["comparison"] = comparison
        if not RESULTS_PATH.exists():
            RESULTS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
        else:
            print("Historical V2 development result preserved.")
    print(json.dumps(result["summary"], indent=2))
