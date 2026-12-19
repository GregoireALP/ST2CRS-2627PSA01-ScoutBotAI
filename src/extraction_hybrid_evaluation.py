"""Compare extraction methods on reviewed questions and measure downstream search quality."""

import csv
import hashlib
import json
from time import perf_counter

from pydantic import ValidationError

from src.criteria_schema import CriteriaRequest, ClarificationNeeded, update_search, validate_catalogue
from src.extraction_pilot import SYSTEM_PROMPT
from src.extraction_training import compare_prediction
from src.extraction_optimization import extract_batch, normalize_output, summarize, is_json_object, validation_errors
from src.extraction_hybrid import hybrid_output, previous_search
from src.recommender import apply_filters, recommend_players


QUESTION_HASHES = {
    "hybrid_development.tsv": "2be6fcf01bdf0de43a143821a8023b02dd7e1b6133a073aa0f59c11b720b74a8",
    "hybrid_test.tsv": "c8a172c327b9b28ed55cf246e212c527524fe90c343f6a3c9a54feac9a7e281d",
}


def load_questions(path):
    """Use exactly the two approved and frozen question sets."""
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != QUESTION_HASHES[path.name]:
        raise ValueError(f"Question set changed: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if not all(row["review_status"] == "approved_human" and row["reviewed_by"] for row in rows):
        raise ValueError("Every question requires human approval.")
    for row in rows:
        row["target"] = CriteriaRequest.model_validate_json(row["target_json"]).model_dump(exclude_unset=True)
        row["prompt"] = [{"role": "system", "content": SYSTEM_PROMPT}] + json.loads(row["history_json"]) + [{"role": "user", "content": row["user"]}]
    return rows


def collect_predictions(model, tokenizer, questions, config, catalogue, device, compute_dtype, save_partial, batch_size=8):
    """Generate each first response once, preserving the historical repair baseline."""
    predictions = []
    start_time = perf_counter()
    for start in range(0, len(questions), batch_size):
        batch = questions[start:start+batch_size]
        batch_results = extract_batch(model, tokenizer, [row["prompt"] for row in batch], config, catalogue, device, compute_dtype)
        if len(batch_results) != len(batch):
            raise ValueError("Missing generation results.")
        for question, result in zip(batch, batch_results):
            predictions.append({"id": question["id"], **result})
        save_partial(predictions)
        print(f"{len(predictions)}/{len(questions)} generated")
    return predictions, perf_counter() - start_time


def score_method(questions, predictions, method, catalogue, players):
    """Reuse stored outputs for all four methods, without extra GPU calls."""
    if predictions is not None and [row["id"] for row in predictions] != [q["id"] for q in questions]:
        raise ValueError("Prediction order differs from question order.")
    rows = []
    start_time = perf_counter()
    for index, question in enumerate(questions):
        prediction = predictions[index] if predictions is not None else {"raw_output": "", "retry": False}
        raw = prediction["raw_output"] if method != "rules" else ""
        if method == "current":
            output = prediction["output"]
        elif method == "normalization":
            output = normalize_output(raw, catalogue)
        elif method in ("rules", "hybrid"):
            output = hybrid_output(question["prompt"], raw, catalogue, use_model=method == "hybrid")
        else:
            raise ValueError(f"Unknown extraction method: {method}")
        row = {"id": question["id"], "intent": question["target"]["intent"], "origin": question.get("origin", "human_reviewed"),
               "target": question["target"], "raw_output": raw, "output": output,
               "retry": method == "current" and prediction["retry"], "syntax_valid": is_json_object(output),
               "raw_syntax_valid": is_json_object(raw), "raw_schema_valid": not validation_errors(raw)}
        row.update(compare_prediction(output, row["target"]))
        rows.append(row)
    postprocess_seconds = perf_counter() - start_time
    return {"method": method, "metrics": summarize(rows), "rows": rows, "postprocess_seconds": postprocess_seconds,
            "recommendations": recommendation_scores(questions, rows, catalogue, players)}


def resolved_search(question, request, catalogue):
    """Use the same state merge and catalogue validation as the dialogue."""
    if request.intent == "refine":
        active = previous_search(question["prompt"])
        if active is None:
            return None
        request = update_search(active, request)
    if request.intent != "recommend":
        return None
    request, _ = validate_catalogue(request, catalogue)
    return request


def recommendation_scores(questions, rows, catalogue, players):
    """Compare end-to-end top five to the ranking from the reviewed request.

    This is a catalogue-based proxy for relevance, not a human relevance judgement.
    Unknown market values are counted separately from verified budget compliance.
    """
    details = []
    for question, row in zip(questions, rows):
        try:
            target = resolved_search(question, CriteriaRequest.model_validate(row["target"]), catalogue)
        except (ValidationError, ClarificationNeeded, ValueError):
            continue
        if target is None:
            continue
        expected = recommend_players(target, players, top_k=5)
        expected_ids = set(expected["player_id"])
        eligible = set(apply_filters(players, target.filters)["player_id"])
        predicted_ids = set()
        unknown = set()
        try:
            predicted = resolved_search(question, CriteriaRequest.model_validate_json(row["output"]), catalogue)
            if predicted is not None:
                ranked = recommend_players(predicted, players, top_k=5)
                predicted_ids = set(ranked["player_id"])
                if target.filters.max_budget_eur is not None:
                    unknown = set(ranked.loc[ranked["market_value_ref_eur"].isna(), "player_id"])
        except (ValidationError, ClarificationNeeded, ValueError):
            pass
        details.append({"id": row["id"], "expected_count": len(expected_ids), "returned_count": len(predicted_ids),
                        "overlap_count": len(expected_ids & predicted_ids), "eligible_count": len(predicted_ids & eligible),
                        "verified_eligible_count": len((predicted_ids & eligible) - unknown), "unknown_budget_count": len(unknown),
                        "expected_ids": sorted(map(int, expected_ids)), "returned_ids": sorted(map(int, predicted_ids))})
    actionable = [row for row in details if row["expected_count"] > 0]
    returned = sum(row["returned_count"] for row in details)
    return {"evaluated": len(details), "with_oracle_candidates": len(actionable),
            "coverage": sum(row["returned_count"] > 0 for row in actionable) / len(actionable) if actionable else None,
            "mean_oracle_recall_at_5": sum(row["overlap_count"] / row["expected_count"] for row in actionable) / len(actionable) if actionable else None,
            "strict_filter_compliance": sum(row["eligible_count"] for row in details) / returned if returned else None,
            "verified_filter_compliance": sum(row["verified_eligible_count"] for row in details) / returned if returned else None,
            "unknown_budget_count": sum(row["unknown_budget_count"] for row in details),
            "false_nonempty": sum(row["expected_count"] == 0 and row["returned_count"] > 0 for row in details), "details": details}
