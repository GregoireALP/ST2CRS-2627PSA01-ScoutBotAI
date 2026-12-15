"""Read reviewed extraction dialogues and prepare prompt-completion pairs."""

import json
from pathlib import Path

import pandas as pd

from src.criteria_schema import ClarificationNeeded, CriteriaRequest, update_search, validate_catalogue
from src.data.join_players import normalize_text


SYSTEM_PROMPT = (
    "Tu extrais les critères de recrutement pour ScoutBot. Réponds avec un seul objet JSON. "
    "Choisis intent parmi recommend, similar, compare, refine, tactical_advice et out_of_scope. "
    "Les autres clés possibles sont filters, preferences, players et clarify. "
    "Filtres stricts : position EA FC, min_age, max_age, max_budget_eur, foot (Left ou Right), league et club. "
    "Préférences : foot, attributes (noms des notes EA FC), play_styles et tactical_role. "
    "players contient des objets avec name et, si connu, club. Pour un affinage, indique seulement les "
    "changements. Une valeur null retire un critère. N'invente pas de valeur pour un champ absent. "
    "Si le coach demande une modification dont la valeur reste ambiguë, utilise clarify avec le chemin du champ."
)


def read_dialogues(paths: list[Path]) -> dict[str, list[dict]]:
    """Keep human-reviewed dialogues and reject leakage between pilot splits."""
    dialogues = {"train": [], "validation": []}
    families = {}
    contexts = {}
    ids = set()

    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                split = row["split"]
                if split not in dialogues:
                    raise ValueError(f"{path}:{line_number}: pilot files only accept train or validation.")
                if row["id"] in ids:
                    raise ValueError(f"Duplicate dialogue ID: {row['id']}.")
                ids.add(row["id"])

                family = row["family_id"]
                if families.setdefault(family, split) != split:
                    raise ValueError(f"Family {family} appears in both pilot splits.")
                if row["source"]["review_status"] != "approved":
                    continue
                if not row["source"].get("reviewed_by") or not row["turns"]:
                    raise ValueError(f"Dialogue {row['id']} needs a reviewer and at least one turn.")
                if row["source"].get("kind") not in ("manual", "synthetic"):
                    raise ValueError(f"Dialogue {row['id']} must be manual or synthetic.")

                #check every supervised prefix, including the first turn of a dialogue
                prefix = []
                for turn in row["turns"]:
                    prefix.append(normalize_text(turn["user"]))
                    if not prefix[-1]:
                        raise ValueError(f"Empty coach message in dialogue {row['id']}.")
                    if contexts.setdefault(tuple(prefix), split) != split:
                        raise ValueError(f"Coach context repeated across splits in dialogue {row['id']}.")
                dialogues[split].append(row)

    parents = {row["id"]: row["family_id"] for row in dialogues["train"] if row["source"]["kind"] == "manual"}
    for split, rows in dialogues.items():
        for row in rows:
            source = row["source"]
            if source["kind"] == "synthetic":
                if split != "train" or parents.get(source.get("parent_id")) != row["family_id"]:
                    raise ValueError(f"Synthetic dialogue {row['id']} needs a reviewed parent in its train family.")

    return dialogues


def dialogue_examples(dialogue: dict, catalogue: pd.DataFrame) -> list[dict]:
    """Check one dialogue and return pairs with only the current JSON as target."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    examples = []
    active_search = None

    for index, turn in enumerate(dialogue["turns"], start=1):
        example_id = f"{dialogue['id']}:{index}"
        try:
            request = CriteriaRequest.model_validate(turn["target"])
            candidate = update_search(active_search, request)
            if request.intent == "refine":
                validate_catalogue(candidate, catalogue)
            else:
                validate_catalogue(request, catalogue)
        except ClarificationNeeded as error:
            if not turn.get("reply", "").strip():
                raise ValueError(f"{example_id}: expected a clarification for {error.field}. {error}") from error
        except ValueError as error:
            raise ValueError(f"{example_id}: {error}") from error
        else:
            active_search = candidate

        text = request.model_dump_json(exclude_unset=True)
        messages.append({"role": "user", "content": turn["user"]})
        examples.append({
            "id": example_id,
            "family_id": dialogue["family_id"],
            "prompt": messages.copy(),
            "completion": [{"role": "assistant", "content": text}],
        })

        #a past clarification belongs to the prompt, never to the json target
        history = text
        if turn.get("reply"):
            history += "\nRelance visible : " + turn["reply"]
        messages.append({"role": "assistant", "content": history})

    return examples
