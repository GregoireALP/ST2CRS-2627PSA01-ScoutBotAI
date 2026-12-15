"""Check our corpus and prepare reproducible human review samples."""

import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from rapidfuzz import fuzz, process

from src.criteria_schema import ClarificationNeeded, CriteriaRequest, load_catalogue, resolve_player, update_search, validate_catalogue
from src.data.join_players import normalize_text


ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "data/training/extraction/full"
QUOTAS = {
    "train": {"recommend": 600, "similar": 350, "compare": 300, "refine": 450, "tactical_advice": 150, "out_of_scope": 150},
    "validation": {"recommend": 60, "similar": 40, "compare": 40, "refine": 60, "tactical_advice": 20, "out_of_scope": 20},
    "test": {"recommend": 75, "similar": 50, "compare": 50, "refine": 65, "tactical_advice": 30, "out_of_scope": 30},
}
RATES = {"train": 0.1, "validation": 0.2, "test_synthetic": 0.2}


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def inspect_dialogues(partitions, catalogue):
    records = []
    errors = []
    families = {}
    prefixes = {}
    ids = set()
    counts = {}
    for split, rows in partitions.items():
        intent_counts = Counter()
        for row in rows:
            if row["id"] in ids:
                errors.append({"id": row["id"], "error": "duplicate dialogue ID"})
            ids.add(row["id"])
            owner = families.setdefault(row["family_id"], split)
            if owner != split:
                errors.append({"id": row["id"], "error": "family crosses partitions"})
            if row["split"] != split:
                errors.append({"id": row["id"], "error": "wrong partition label"})
            active = None
            pending_changes = {}
            prefix = []
            for index, turn in enumerate(row["turns"], 1):
                identifier = f"{row['id']}:{index}"
                flags = list(turn.get("review_flags", []))
                text = turn["user"]
                if not text.strip():
                    errors.append({"id": identifier, "error": "empty coach message"})
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if turn.get("original_user_sha256", digest) != digest:
                    errors.append({"id": identifier, "error": "original wording checksum changed"})
                prefix.append(normalize_text(text))
                previous = prefixes.setdefault(tuple(prefix), (split, identifier))
                if previous != (split, identifier):
                    flags.append("duplicate_context")
                    if previous[0] != split:
                        errors.append({"id": identifier, "other": previous[1], "error": "identical context crosses partitions"})
                try:
                    request = CriteriaRequest.model_validate(turn["target"])
                except ValueError as error:
                    errors.append({"id": identifier, "error": str(error)})
                    continue
                intent_counts[request.intent] += 1
                if request.intent == "refine" and active is not None:
                    active_data = active.model_dump(exclude_unset=True)
                    changes = request.model_dump(exclude_unset=True)
                    for section in ("filters", "preferences"):
                        for field, value in changes.get(section, {}).items():
                            absent = active_data.get(section, {}).get(field) is None
                            pending = pending_changes.get(section, {}).get(field) is not None
                            if value is None and absent and not pending:
                                errors.append({"id": identifier, "error": f"deletion of absent criterion: {section}.{field}"})
                outcome = "passed"
                player_ids = []
                try:
                    candidate = update_search(active, request)
                    checked = candidate if request.intent == "refine" else request
                    _, player_ids = validate_catalogue(checked, catalogue)
                except ClarificationNeeded as error:
                    pending_changes = request.model_dump(exclude_unset=True)
                    outcome = "clarification:" + error.field
                    simple_missing_player = error.field == "players" and (
                        (request.intent == "similar" and not request.players)
                        or (request.intent == "compare" and len(request.players or []) < 2)
                    )
                    if simple_missing_player:
                        for reference in request.players or []:
                            try:
                                resolve_player(reference, catalogue)
                            except ClarificationNeeded:
                                simple_missing_player = False
                    if not simple_missing_player:
                        flags.append(outcome)
                    if error.field == "search":
                        flags.append("refinement_without_valid_search")
                except ValueError as error:
                    outcome = "invalid_transition"
                    errors.append({"id": identifier, "error": str(error)})
                else:
                    active = candidate
                    pending_changes = {}
                if request.clarify in ("filters.min_age", "filters.max_age"):
                    proposed = request.model_dump(exclude_unset=True)
                    proposed.pop("clarify")
                    try:
                        update_search(active, CriteriaRequest.model_validate(proposed))
                    except ValueError:
                        flags.append("contradiction_independently_checked")
                records.append({
                    "id": identifier, "dialogue_id": row["id"], "turn_index": index,
                    "split": split, "intent": request.intent, "family_id": row["family_id"],
                    "kind": row["source"]["kind"], "outcome": outcome,
                    "flags": sorted(set(flags)), "player_ids": player_ids,
                    "previously_reviewed": row["source"].get("review_status") == "approved"
                    and row["source"].get("reviewed_by") in ("Anaëlle", "Grégoire"),
                })
        counts[split] = dict(intent_counts)
        if dict(intent_counts) != QUOTAS[split]:
            errors.append({"split": split, "error": "intent quotas differ", "actual": dict(intent_counts)})
    return records, counts, errors


def prepare_samples(records, seed=42):
    rng = random.Random(seed)
    selected = {}
    sample_counts = {}
    for subset, rate in RATES.items():
        split = "test" if subset == "test_synthetic" else subset
        groups = defaultdict(list)
        for record in records:
            if record["split"] == split and record["kind"] == "synthetic":
                groups[record["intent"]].append(record)
        count = 0
        for intent in sorted(groups):
            group = sorted(groups[intent], key=lambda item: item["id"])
            sample = rng.sample(group, math.ceil(len(group) * rate))
            count += len(sample)
            for record in sample:
                selected[record["id"]] = dict(record, subset=subset, review_reasons=["stratified_sample"])
        sample_counts[subset] = count
    for record in records:
        if record["flags"]:
            subset = "test_synthetic" if record["split"] == "test" else record["split"]
            if record["kind"] == "manual" and record["previously_reviewed"]:
                continue
            item = selected.setdefault(record["id"], dict(record, subset=subset, review_reasons=[]))
            item["review_reasons"] += record["flags"]
    return sorted(selected.values(), key=lambda item: item["id"]), sample_counts


def review_progress(selected, decisions, hashes):
    required = {item["id"]: item for item in selected if not item["previously_reviewed"]}
    accepted = set()
    corrections = []
    for decision in decisions:
        identifier = decision["id"]
        if identifier not in required or identifier in accepted or identifier in corrections:
            raise ValueError(f"Unknown or duplicate review ID: {identifier}")
        split = required[identifier]["split"]
        if decision.get("dataset_sha256") != hashes[split]:
            raise ValueError(f"Review refers to a different dataset version: {identifier}")
        if decision.get("reviewed_by") not in ("Anaëlle", "Anaëlle Pollart", "Grégoire") or not decision.get("date"):
            raise ValueError(f"A real reviewer and date are required: {identifier}")
        if decision["decision"] == "approved":
            accepted.add(identifier)
        elif decision["decision"] == "needs_correction":
            corrections.append(identifier)
        else:
            raise ValueError(f"Unknown review decision: {identifier}")
    return {"pending_ids": sorted(set(required) - accepted - set(corrections)),
            "approved_count": len(accepted), "needs_correction": corrections}


def compare_partitions(partitions):
    texts = {}
    for split, rows in partitions.items():
        texts[split] = [(f"{row['id']}:{i}", normalize_text(turn["user"]))
                        for row in rows for i, turn in enumerate(row["turns"], 1)]
    matches = []
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        choices = [text for _, text in texts[right]]
        for identifier, text in texts[left]:
            for _, score, index in process.extract(text, choices, scorer=fuzz.ratio, score_cutoff=92, limit=3):
                other = texts[right][index][0]
                matches.append({"id": identifier, "other": other, "ratio": round(score, 2)})
    return matches


def write_reviews(selected, partitions, records):
    directory = FULL / "review"
    directory.mkdir(exist_ok=True)
    lookup = {row["id"]: row for rows in partitions.values() for row in rows}
    outcomes = {record["id"]: record["outcome"] for record in records}
    contexts = {}
    for row in lookup.values():
        active = None
        pending = None
        for index, turn in enumerate(row["turns"], 1):
            context = {}
            if active is not None:
                context["active"] = active.model_dump(exclude_unset=True)
            if pending is not None:
                context["pending"] = pending
            contexts[f"{row['id']}:{index}"] = json.dumps(context, ensure_ascii=False) if context else "—"
            request = CriteriaRequest.model_validate(turn["target"])
            if outcomes[f"{row['id']}:{index}"] == "passed":
                active = update_search(active, request)
                pending = None
            else:
                pending = turn["target"]
    for subset in RATES:
        items = [item for item in selected if item["subset"] == subset and not item["previously_reviewed"]]
        lines = [f"# Our {subset} review", "", "We record our selected cases here and their approval status in decisions.jsonl. The context shows the last valid search and any pending request.", "",
                 "| ID | Necessary context | Coach request | Annotated criteria |", "| --- | --- | --- | --- |"]
        for item in items:
            row = lookup[item["dialogue_id"]]
            turn = row["turns"][item["turn_index"] - 1]
            values = [item["id"], contexts[item["id"]], turn["user"], json.dumps(turn["target"], ensure_ascii=False)]
            escaped = [value.replace("|", "&#124;").replace("\n", "<br>") for value in values]
            lines.append("| " + " | ".join(escaped) + " |")
        (directory / f"{subset}_review.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(directory / "required_reviews.json", selected)


def diversity_summary(rows):
    positions = Counter()
    leagues = Counter()
    clubs = Counter()
    strict_feet = Counter()
    preferred_feet = Counter()
    attributes = Counter()
    styles = Counter()
    family_sizes = Counter()
    budgets = []
    ages = []
    for row in rows:
        family_sizes[row["family_id"]] += len(row["turns"])
        for turn in row["turns"]:
            filters = turn["target"].get("filters", {})
            preferences = turn["target"].get("preferences", {})
            for key, counts in [("position", positions), ("league", leagues), ("club", clubs), ("foot", strict_feet)]:
                if filters.get(key) is not None:
                    counts[filters[key]] += 1
            if preferences.get("foot") is not None:
                preferred_feet[preferences["foot"]] += 1
            attributes.update(preferences.get("attributes") or [])
            styles.update(preferences.get("play_styles") or [])
            for key in ("min_age", "max_age"):
                if filters.get(key) is not None:
                    ages.append(filters[key])
            if filters.get("max_budget_eur") is not None:
                budgets.append(filters["max_budget_eur"])
    return {"dialogues": len(rows), "families": len(family_sizes), "largest_family_targets": max(family_sizes.values()),
            "multi_turn_targets": sum(len(row["turns"]) for row in rows if len(row["turns"]) > 1),
            "unique_messages": len({normalize_text(turn["user"]) for row in rows for turn in row["turns"]}),
            "positions": dict(positions), "leagues": dict(leagues), "clubs": dict(clubs),
            "strict_feet": dict(strict_feet), "preferred_feet": dict(preferred_feet),
            "attributes": dict(attributes), "play_styles": dict(styles),
            "age_bound_range": [min(ages), max(ages)] if ages else None,
            "budget_range_eur": [min(budgets), max(budgets)] if budgets else None}


def verify_frozen_files(manifest, directory=FULL):
    for name, expected in manifest["files_sha256"].items():
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen dataset changed: {name}")


def main():
    manifest_path = FULL / "dataset_manifest.json"
    if manifest_path.exists():
        verify_frozen_files(json.loads(manifest_path.read_text(encoding="utf-8")))
    partitions = {split: read_jsonl(FULL / f"{split}.jsonl") for split in ("train", "validation")}
    partitions["test"] = read_jsonl(FULL / "test_human.jsonl") + read_jsonl(FULL / "test_synthetic.jsonl")
    test_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in partitions["test"])
    if (FULL / "test.jsonl").read_text(encoding="utf-8") != test_text:
        raise ValueError("Combined test differs from its subsets; no dataset file was overwritten")
    records, counts, errors = inspect_dialogues(partitions, load_catalogue())
    near = compare_partitions(partitions)
    by_id = {record["id"]: record for record in records}
    for pair in near:
        for identifier in (pair["id"], pair["other"]):
            by_id[identifier]["flags"].append("cross_partition_lexical_similarity")
    selected, sample_counts = prepare_samples(records)
    feedback_path = FULL / "review/human_feedback_summary.json"
    feedback = json.loads(feedback_path.read_text(encoding="utf-8")) if feedback_path.exists() else None
    if feedback:
        selected_by_id = {item["id"]: item for item in selected}
        for correction in feedback["corrections"].values():
            for identifier in correction["affected_context_ids"]:
                record = by_id[identifier]
                subset = "test_synthetic" if record["split"] == "test" else record["split"]
                selected_by_id.setdefault(identifier, dict(record, subset=subset, review_reasons=["changed_since_human_feedback"]))
        selected = sorted(selected_by_id.values(), key=lambda item: item["id"])
    write_reviews(selected, partitions, records)
    hashes = {split: hashlib.sha256((FULL / f"{split}.jsonl").read_bytes()).hexdigest() for split in QUOTAS}
    decision_file = FULL / "review/decisions.jsonl"
    progress = review_progress(selected, read_jsonl(decision_file) if decision_file.exists() else [], hashes)
    complete = not progress["pending_ids"] and not progress["needs_correction"]
    status = "blocked_automatic_checks" if errors else ("accepted" if complete else "awaiting_human_review")
    report = {"status": status,
              "seed": 42, "counts": counts, "automatic_errors": errors,
              "catalogue_outcomes": dict(Counter(record["outcome"] for record in records)),
              "stratified_sample_counts": sample_counts, "required_review_count": len(selected),
              "pending_review_count": len(progress["pending_ids"]), "review_progress": progress, "near_duplicate_pairs": near,
              "note": "Lexical similarity flags require ancestry review; a threshold cannot establish independence.",
              "diversity": {split: diversity_summary(rows) for split, rows in partitions.items()},
              "sha256": hashes,
              "human_review_completed": complete, "fine_tuning_allowed": False}
    report["human_feedback_received"] = feedback is not None
    report["human_feedback_scope"] = feedback.get("scope") if feedback else None
    report["environment"] = {"python": sys.version.split()[0], "packages": {name: version(name) for name in ("pandas", "pydantic", "rapidfuzz", "pyarrow")}}
    write_json(FULL / "quality_report.json", report)
    write_json(FULL / "turn_checks.json", records)
    print(json.dumps({key: report[key] for key in ["status", "counts", "catalogue_outcomes", "stratified_sample_counts", "pending_review_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
