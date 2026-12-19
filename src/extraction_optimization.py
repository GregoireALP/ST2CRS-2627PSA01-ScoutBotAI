"""Versioned extraction prompts, controlled generation and validation metrics."""

import csv
import json
import re
from collections import Counter
from contextlib import nullcontext
from typing import get_args

from pydantic import ValidationError

from src.criteria_schema import (
    Attribute, Position, ClarifyField, CriteriaRequest, CLUB_ALIASES,
    LEAGUE_ALIASES, ClarificationNeeded, resolve_label, split_play_styles,
)
from src.data.join_players import normalize_text
from src.extraction_pilot import SYSTEM_PROMPT
from src.extraction_training import compare_prediction, criteria_items, score_predictions


ATTRIBUTE_GUIDE = {
    "PAC": "vitesse globale", "SHO": "tir global", "PAS": "passe globale",
    "DRI": "dribble global", "DEF": "défense globale", "PHY": "physique global",
    "Acceleration": "démarrage, accélération", "Sprint Speed": "vitesse de pointe",
    "Positioning": "placement offensif", "Finishing": "finition",
    "Shot Power": "puissance de frappe", "Long Shots": "tirs de loin",
    "Volleys": "reprises de volée", "Penalties": "penalties",
    "Vision": "vision du jeu", "Crossing": "centres",
    "Free Kick Accuracy": "précision des coups francs", "Short Passing": "passes courtes",
    "Long Passing": "passes longues", "Curve": "effet du ballon",
    "Dribbling": "élimination par le dribble", "Agility": "agilité, changements de direction",
    "Balance": "équilibre", "Reactions": "réactions du joueur de champ",
    "Ball Control": "contrôle, toucher de balle", "Composure": "sang-froid",
    "Interceptions": "interceptions", "Heading Accuracy": "précision de la tête",
    "Def Awareness": "placement défensif", "Standing Tackle": "tacles debout",
    "Sliding Tackle": "tacles glissés", "Jumping": "détente",
    "Stamina": "endurance", "Strength": "force physique", "Aggression": "agressivité",
    "GK Diving": "plongeons", "GK Handling": "prises de balle",
    "GK Kicking": "dégagements au pied", "GK Positioning": "placement du gardien",
    "GK Reflexes": "réflexes du gardien",
}


def enhanced_prompt(catalogue):
    """Describe the real contract and football vocabulary in French."""
    assert set(ATTRIBUTE_GUIDE) == set(get_args(Attribute))
    attributes = "; ".join(f"{label} = {meaning}" for label, meaning in ATTRIBUTE_GUIDE.items())
    leagues = ", ".join(sorted(catalogue["League"].dropna().unique()))
    styles = set()
    for cell in catalogue["play style"].dropna():
        styles.update(label.removesuffix("+") for label in split_play_styles(cell))
    return (
        "ScoutBot : extrais la demande du coach. Un seul objet JSON, sans Markdown.\n"
        "intent : recommend=nouvelle recherche (filters/preferences, jamais players), similar=profil d'un joueur "
        "(1 référence + critères), compare=jusqu'à 2 références (uniquement players/clarify), "
        "refine=changements seuls (null retire), tactical_advice=conseil tactique, out_of_scope=hors sujet "
        "(ces deux derniers : intent seul).\n"
        "filters=contraintes strictes : position,min_age,max_age,max_budget_eur (entier, 1 M€=1000000),foot (Left/Right),league,club. "
        "Age <N : max_age=N-1 ; >N : min_age=N+1.\n"
        "Postes : GK gardien, CB central, LB arrière gauche, RB arrière droit, CDM milieu défensif, "
        "CM milieu central, CAM milieu offensif, LM milieu gauche, RM milieu droit, LW ailier gauche, "
        "RW ailier droit, ST avant-centre.\n"
        "preferences souhaitées : foot (Left/Right),attributes (liste EA FC),play_styles (liste),tactical_role (fonction tactique). "
        "Les qualités demandées vont dans attributes ; distingue note globale et qualité précise.\n"
        f"Attributs EA FC : {attributes}.\n"
        f"Championnats du catalogue : {leagues}. PlayStyles : {', '.join(sorted(styles))}. "
        "PlayStyle + si explicite. players=[{name,club si précisé}]. N'invente aucun nom, âge, budget ou qualité. "
        "Omettre tout champ absent. Si un critère demandé est ambigu/manquant : clarify=chemin du champ, ne pas remplir ce champ. "
        f"Champs de clarification autorisés : {', '.join(get_args(ClarifyField))}. "
        "Pour une recherche sans aucun critère exploitable, clarify=filters.position."
    )


def select_few_shot(train_pairs):
    """Select two demonstrations from the frozen training set only."""
    recommendation = None
    clarification = None
    for row in train_pairs:
        target = json.loads(row["completion"][0]["content"])
        if len(row["prompt"]) != 2:
            continue
        if recommendation is None and target["intent"] == "recommend" and len(
            (target.get("preferences") or {}).get("attributes") or []
        ) >= 2:
            recommendation = row
        if clarification is None and target.get("clarify"):
            clarification = row
        if recommendation is not None and clarification is not None:
            break
    if recommendation is None or clarification is None:
        raise ValueError("The training corpus must contain both demonstration types.")
    return [
        {"id": row["id"], "question": row["prompt"][-1]["content"],
         "answer": row["completion"][0]["content"]}
        for row in (recommendation, clarification)
    ]


def inference_configs(catalogue, train_pairs):
    prompt = enhanced_prompt(catalogue)
    examples = select_few_shot(train_pairs)
    demonstrations = "\n".join(
        f"Coach : {example['question']}\nJSON : {example['answer']}" for example in examples
    )
    return [
        {"name": "v1", "system_prompt": SYSTEM_PROMPT, "normalize": False, "retry": False,
         "examples": []},
        {"name": "v2_prompt", "system_prompt": prompt, "normalize": True, "retry": True,
         "examples": []},
        {"name": "v2_few_shot", "system_prompt": prompt + "\nExemples :\n" + demonstrations,
         "normalize": True, "retry": True, "examples": examples},
    ]


def set_system_prompt(messages, config):
    remaining = messages[1:] if messages and messages[0]["role"] == "system" else messages
    return [{"role": "system", "content": config["system_prompt"]}, *remaining]


def load_approved_supplement(path):
    """Use only the separately approved additional training examples."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Supplement must contain unique examples.")
    pairs = []
    for row in rows:
        if row["review_status"] != "approved_human" or not row.get("reviewed_by", "").strip():
            raise ValueError(f"{row['id']} needs explicit human approval before training.")
        target = CriteriaRequest.model_validate_json(row["target_json"])
        pairs.append({
            "id": row["id"],
            "family_id": row["id"],
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": row["user"]}],
            "completion": [{"role": "assistant", "content": target.model_dump_json(exclude_unset=True)}],
            "origin": "approved_supplement",
        })
    return pairs


def normalize_output(text, catalogue):
    """Normalize explicit values only; never supply a missing criterion."""
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return text
    if not isinstance(data, dict):
        return text
    labels = {normalize_text(label): label for label in get_args(Attribute)}
    for section in ("filters", "preferences"):
        values = data.get(section)
        if not isinstance(values, dict):
            continue
        if isinstance(values.get("foot"), str):
            foot = values["foot"].strip().casefold()
            values["foot"] = {"left": "Left", "gauche": "Left", "right": "Right",
                              "droit": "Right", "droite": "Right"}.get(foot, values["foot"])
        if section == "filters":
            position = values.get("position")
            if isinstance(position, str) and position.strip().upper() in get_args(Position):
                values["position"] = position.strip().upper()
            for field, column, aliases in (("club", "Team", CLUB_ALIASES),
                                           ("league", "League", LEAGUE_ALIASES)):
                if isinstance(values.get(field), str):
                    try:
                        values[field] = resolve_label(values[field], catalogue[column], aliases, "filters." + field)
                    except ClarificationNeeded:
                        pass
        if section == "preferences" and isinstance(values.get("attributes"), list):
            values["attributes"] = [
                labels.get(normalize_text(value), value) if isinstance(value, str) else value
                for value in values["attributes"]
            ]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def validation_errors(text):
    try:
        CriteriaRequest.model_validate_json(text)
    except ValidationError as error:
        return [".".join(map(str, item["loc"])) + ": " + item["msg"] for item in error.errors()[:5]]
    return []


def generate_batch(model, tokenizer, messages, device, compute_dtype):
    import torch
    from transformers import GenerationConfig

    padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        texts = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                 for prompt in messages]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        precision = torch.autocast(device_type="cuda", dtype=compute_dtype) if str(device).startswith("cuda") else nullcontext()
        model.eval()
        generation = GenerationConfig(
            do_sample=False, max_new_tokens=256,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        with torch.inference_mode(), precision:
            output = model.generate(**encoded, generation_config=generation, use_cache=True)
        return tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
    finally:
        tokenizer.padding_side = padding


def extract_batch(model, tokenizer, messages, config, catalogue, device, compute_dtype):
    """Use the selected prompt, normalization and one optional repair attempt."""
    prompts = [set_system_prompt(prompt, config) for prompt in messages]
    outputs = generate_batch(model, tokenizer, prompts, device, compute_dtype)
    results = []
    retry_prompts, retry_indices = [], []
    for index, raw in enumerate(outputs):
        raw = raw.strip()
        answer = normalize_output(raw, catalogue) if config["normalize"] else raw
        errors = validation_errors(answer)
        results.append({"raw_output": raw, "output": answer, "retry": False, "initial_errors": errors})
        if errors and config["retry"]:
            retry_prompts.append(prompts[index] + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Corrige le JSON pour respecter le contrat et la demande initiale. "
                 "N'invente aucun critère. Erreurs : " + " ; ".join(errors)},
            ])
            retry_indices.append(index)
    if retry_prompts:
        answers = generate_batch(model, tokenizer, retry_prompts, device, compute_dtype)
        for index, raw in zip(retry_indices, answers):
            results[index]["retry"] = True
            results[index]["retry_output"] = raw.strip()
            results[index]["output"] = normalize_output(raw.strip(), catalogue)
    return results


def extract_message(model, tokenizer, messages, config, catalogue, device, compute_dtype):
    """Adapter for the existing dialogue extractor callback."""
    return extract_batch(model, tokenizer, [messages], config, catalogue, device, compute_dtype)[0]["output"]


def is_json_object(text):
    try:
        return isinstance(json.loads(text), dict)
    except (ValueError, TypeError):
        return False


def evaluate_pairs(model, tokenizer, pairs, config, catalogue, device, compute_dtype, batch_size=8):
    from time import perf_counter
    from tqdm.auto import tqdm

    start_time = perf_counter()
    rows = []
    for start in tqdm(range(0, len(pairs), batch_size), desc=config["name"]):
        batch = pairs[start:start + batch_size]
        outputs = extract_batch(model, tokenizer, [row["prompt"] for row in batch], config,
                                catalogue, device, compute_dtype)
        for pair, output in zip(batch, outputs):
            target = json.loads(pair["completion"][0]["content"])
            row = {"id": pair["id"], "origin": pair.get("test_origin"), "intent": target["intent"],
                   "target": target, **output}
            row["raw_syntax_valid"] = is_json_object(row["raw_output"])
            row["syntax_valid"] = is_json_object(row["output"])
            row["raw_schema_valid"] = not validation_errors(row["raw_output"])
            row.update(compare_prediction(row["output"], target))
            rows.append(row)
    return {"config": config, "seconds": perf_counter() - start_time,
            "metrics": summarize(rows), "rows": rows}


def metrics_with_syntax(rows):
    summary = score_predictions(rows)
    summary["syntax_valid"] = sum(row["syntax_valid"] for row in rows) / len(rows)
    summary["raw_syntax_valid"] = sum(row["raw_syntax_valid"] for row in rows) / len(rows)
    summary["raw_schema_valid"] = sum(row["raw_schema_valid"] for row in rows) / len(rows)
    summary["retries"] = sum(row["retry"] for row in rows)
    return summary


def field_scores(rows):
    counts = {}
    errors = Counter()
    for row in rows:
        expected = criteria_items(row["target"])
        if row["valid_json"]:
            predicted = criteria_items(CriteriaRequest.model_validate_json(row["output"]).model_dump(exclude_unset=True))
            if not row["exact_match"]:
                errors["semantic"] += 1
        else:
            predicted = set()
            errors["schema" if row["syntax_valid"] else "syntax"] += 1
        for field in {item[0] for item in expected | predicted}:
            count = counts.setdefault(field, Counter())
            expected_field = {item for item in expected if item[0] == field}
            predicted_field = {item for item in predicted if item[0] == field}
            count["expected"] += len(expected_field)
            count["predicted"] += len(predicted_field)
            count["correct"] += len(expected_field & predicted_field)
            if expected_field:
                count["expected_rows"] += 1
                count["exact_rows"] += expected_field == predicted_field
    by_field = {}
    for field, count in sorted(counts.items()):
        precision = count["correct"] / count["predicted"] if count["predicted"] else 0
        recall = count["correct"] / count["expected"] if count["expected"] else 0
        by_field[field] = {**count, "precision": precision, "recall": recall,
                           "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0}
    return by_field, dict(errors)


def attribute_coverage(rows):
    """Measure exact attribute lists and individual expected attributes."""
    counts = {}
    exact_lists = 0
    expected_lists = 0
    for row in rows:
        expected = set((row["target"].get("preferences") or {}).get("attributes") or [])
        if not expected:
            continue
        expected_lists += 1
        predicted = set()
        if row["valid_json"]:
            request = CriteriaRequest.model_validate_json(row["output"])
            predicted = set(request.preferences.attributes or [])
        exact = expected == predicted
        exact_lists += exact
        for label in expected:
            count = counts.setdefault(label, Counter())
            count["expected"] += 1
            count["found"] += label in predicted
            count["exact_lists"] += exact
    by_attribute = {label: {**count, "recall": count["found"] / count["expected"],
                            "exact_rate": count["exact_lists"] / count["expected"]}
                    for label, count in sorted(counts.items())}
    return {
        "expected_lists": expected_lists,
        "exact_list_rate": exact_lists / expected_lists if expected_lists else 0,
        "macro_recall": sum(row["recall"] for row in by_attribute.values()) / len(by_attribute) if by_attribute else 0,
        "by_attribute": by_attribute,
    }


def summarize(rows):
    """Keep the original scoring and add error and field breakdowns."""
    summary = metrics_with_syntax(rows)
    by_intent = {intent: metrics_with_syntax([row for row in rows if row["intent"] == intent])
                 for intent in sorted({row["intent"] for row in rows})}
    by_origin = {origin: metrics_with_syntax([row for row in rows if row["origin"] == origin])
                 for origin in ("human", "synthetic") if any(row["origin"] == origin for row in rows)}
    by_field, errors = field_scores(rows)
    recommend_fields, recommend_errors = field_scores([row for row in rows if row["intent"] == "recommend"])
    return {"all": summary, "by_intent": by_intent, "by_origin": by_origin,
            "by_field": by_field, "recommend_fields": recommend_fields,
            "errors": errors, "recommend_errors": recommend_errors,
            "attribute_coverage": attribute_coverage(rows)}


def selection_score(result):
    """Prioritize recommendation while keeping global criterion quality."""
    overall, recommendation = result["metrics"]["all"], result["metrics"]["by_intent"]["recommend"]
    historical = (2 * recommendation["exact_match"] + recommendation["item_f1"] +
                  overall["exact_match"] + overall["item_f1"]) / 5
    if "attribute_validation" not in result:
        return historical
    coverage = result["attribute_validation"]["metrics"]["attribute_coverage"]["exact_list_rate"]
    return 0.75 * historical + 0.25 * coverage


def select_best(results):
    baseline = results[0]["metrics"]
    eligible = []
    for result in results:
        current = result["metrics"]
        if all(current["all"][key] >= baseline["all"][key] - 0.05
               for key in ("valid_json", "intent_accuracy")) and all(
            current["by_intent"][intent]["exact_match"] >= values["exact_match"] - 0.05
            for intent, values in baseline["by_intent"].items() if intent != "recommend"
        ):
            if "attribute_validation" in results[0]:
                base_coverage = results[0]["attribute_validation"]["metrics"]["attribute_coverage"]["exact_list_rate"]
                coverage = result["attribute_validation"]["metrics"]["attribute_coverage"]["exact_list_rate"]
                if coverage < base_coverage - 0.05:
                    continue
            eligible.append(result)
    return max(eligible, key=selection_score)


def meets_targets(result):
    overall = result["metrics"]["all"]
    recommendation = result["metrics"]["by_intent"]["recommend"]
    coverage_ok = ("attribute_validation" not in result or
                   result["attribute_validation"]["metrics"]["attribute_coverage"]["exact_list_rate"] >= 0.70)
    return (overall["valid_json"] >= 0.90 and overall["intent_accuracy"] >= 0.90 and
            overall["item_f1"] >= 0.80 and overall["exact_match"] >= 0.60 and
            recommendation["exact_match"] >= 0.50 and coverage_ok)
