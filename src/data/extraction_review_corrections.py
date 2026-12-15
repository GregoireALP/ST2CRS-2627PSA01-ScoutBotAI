"""Apply recorded corrections from one partition without reading the others."""

import hashlib
import json
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parents[2] / "data/training/extraction/full/review"


def apply_corrections(rows, partition):
    path = DIRECTORY / f"corrections_{partition}.jsonl"
    if not path.exists():
        return rows
    turns = {f"{row['id']}:{index}": turn for row in rows for index, turn in enumerate(row["turns"], 1)}
    for line in path.read_text(encoding="utf-8").splitlines():
        change = json.loads(line)
        turn = turns[change["id"]]
        current = {key: turn[key] for key in ("user", "target")}
        if current == change["after"]:
            continue
        if current != change["before"]:
            raise ValueError(f"Correction refers to a different source version: {change['id']}")
        turn.update(change["after"])
        if "original_user_sha256" in turn:
            turn["original_user_sha256"] = hashlib.sha256(turn["user"].encode("utf-8")).hexdigest()
    return rows
