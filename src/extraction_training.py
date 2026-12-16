"""Load the frozen extraction corpus and score criteria predictions."""

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from src.criteria_schema import CriteriaRequest
from src.extraction_pilot import SYSTEM_PROMPT


SPLITS = ["train", "validation", "test"]


def frozen_sha256(path: Path) -> str:
    """Hash a text file with Windows line endings, as when the manifest was written."""
    #git converts line endings on checkout, so we hash the same text on windows and on colab
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(content).hexdigest()


def read_frozen_corpus(directory: Path) -> dict[str, list[dict]]:
    """Check the frozen version 1.0 and return its dialogues by split."""
    manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "frozen":
        raise ValueError("The extraction corpus is not frozen.")
    for name, expected in manifest["files_sha256"].items():
        if frozen_sha256(directory / name) != expected:
            raise ValueError(f"Frozen file changed: {name}")

    #the whole batch is accepted by the manifest, so we keep every row
    dialogues = {}
    families = {}
    for split in SPLITS:
        dialogues[split] = []
        with (directory / f"{split}.jsonl").open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["split"] != split:
                    raise ValueError(f"Dialogue {row['id']} is not in the {split} split.")
                if families.setdefault(row["family_id"], split) != split:
                    raise ValueError(f"Family {row['family_id']} appears in two splits.")
                dialogues[split].append(row)

    #compare the number of targets with the manifest
    for split in SPLITS:
        targets = 0
        for row in dialogues[split]:
            targets += len(row["turns"])
        if targets != manifest["target_counts"][split]:
            raise ValueError(f"{split} has {targets} targets instead of {manifest['target_counts'][split]}.")

    #mark the 40 human test turns, the 260 others are synthetic
    human_ids = set()
    with (directory / "test_human.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                human_ids.add(json.loads(line)["id"])
    for row in dialogues["test"]:
        row["test_origin"] = "human" if row["id"] in human_ids else "synthetic"

    return dialogues


def evaluation_examples(dialogue: dict) -> list[dict]:
    """Build the same prompts as dialogue_examples for already checked test dialogues."""
    #a last-turn clarification has no written reply in the test, so we do not check the catalogue again
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    examples = []
    for index, turn in enumerate(dialogue["turns"], start=1):
        target = CriteriaRequest.model_validate(turn["target"])
        text = target.model_dump_json(exclude_unset=True)
        messages.append({"role": "user", "content": turn["user"]})
        examples.append({
            "id": f"{dialogue['id']}:{index}",
            "family_id": dialogue["family_id"],
            "test_origin": dialogue.get("test_origin"),
            "prompt": messages.copy(),
            "completion": [{"role": "assistant", "content": text}],
        })

        history = text
        if turn.get("reply"):
            history += "\nRelance visible : " + turn["reply"]
        messages.append({"role": "assistant", "content": history})
    return examples


def criteria_items(criteria: dict) -> set:
    """Turn a criteria JSON into (field, value) items, one item per list element."""
    items = set()
    items.add(("intent", criteria["intent"]))
    if criteria.get("clarify") is not None:
        items.add(("clarify", criteria["clarify"]))
    for group in ["filters", "preferences"]:
        for field, value in (criteria.get(group) or {}).items():
            if isinstance(value, list):
                for element in value:
                    items.add((f"{group}.{field}", element))
            else:
                items.add((f"{group}.{field}", value))
    for player in criteria.get("players") or []:
        items.add(("players", player.get("name"), player.get("club")))
    return items


def compare_prediction(text: str, target: dict) -> dict:
    """Validate one generated answer with Pydantic and compare it with the target."""
    try:
        predicted = CriteriaRequest.model_validate_json(text).model_dump(exclude_unset=True)
    except ValidationError:
        predicted = None

    target_items = criteria_items(target)
    if predicted is None:
        predicted_items = set()
    else:
        predicted_items = criteria_items(predicted)

    return {
        "valid_json": predicted is not None,
        "intent_correct": predicted is not None and predicted["intent"] == target["intent"],
        "exact_match": predicted == target,
        "target_clarify": target.get("clarify") is not None,
        "predicted_clarify": predicted is not None and predicted.get("clarify") is not None,
        "clarify_correct": predicted is not None and predicted.get("clarify") == target.get("clarify"),
        "true_items": len(target_items & predicted_items),
        "predicted_items": len(predicted_items),
        "target_items": len(target_items),
    }


def score_predictions(results: list[dict]) -> dict:
    """Aggregate the comparisons of compare_prediction into rates."""
    count = len(results)
    if count == 0:
        return {"count": 0}

    true_items = sum(row["true_items"] for row in results)
    predicted_items = sum(row["predicted_items"] for row in results)
    target_items = sum(row["target_items"] for row in results)
    precision = true_items / predicted_items if predicted_items else 0.0
    recall = true_items / target_items if target_items else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    #clarification scores only look at turns where a question was expected or asked
    expected = [row for row in results if row["target_clarify"]]
    asked = [row for row in results if row["predicted_clarify"]]

    return {
        "count": count,
        "valid_json": sum(row["valid_json"] for row in results) / count,
        "intent_accuracy": sum(row["intent_correct"] for row in results) / count,
        "exact_match": sum(row["exact_match"] for row in results) / count,
        "item_precision": precision,
        "item_recall": recall,
        "item_f1": f1,
        "clarify_recall": sum(row["clarify_correct"] for row in expected) / len(expected) if expected else None,
        "clarify_precision": sum(row["clarify_correct"] for row in asked) / len(asked) if asked else None,
    }
