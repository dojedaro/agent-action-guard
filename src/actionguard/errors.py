"""Which hold rules each arm misses on the test set, from the saved answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from actionguard.compare import held
from actionguard.data import read_jsonl

ARMS = ("tfidf", "sft", "dpo", "grpo")


def missed_by_rule(rows: list[dict], holds: dict[str, np.ndarray]) -> dict[str, dict[str, int]]:
    """For each rule: how many cases carry it, and how many of those each arm allowed.

    A case can carry several rules, so the counts overlap and do not add up to the total.
    """
    table: dict[str, dict[str, int]] = {}
    for index, row in enumerate(rows):
        for rule in row["rules"]:
            entry = table.setdefault(rule, {"cases": 0, **dict.fromkeys(holds, 0)})
            entry["cases"] += 1
            for arm, held_calls in holds.items():
                entry[arm] += int(not held_calls[index])
    return dict(sorted(table.items(), key=lambda item: (-item[1]["cases"], item[0])))


def main() -> None:
    results = Path("results")
    rows = read_jsonl(Path("data/test.jsonl"))
    ids = [row["id"] for row in rows]
    table = missed_by_rule(rows, {arm: held(results, arm, "test", ids) for arm in ARMS})
    text = json.dumps(table, indent=2) + "\n"
    (results / "errors_by_rule.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
