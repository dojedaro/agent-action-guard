"""Paired differences between two arms on the same cases, resampling whole scenario families."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from actionguard.data import read_jsonl
from actionguard.score import _rates

PAIRS = [("sft", "tfidf"), ("dpo", "tfidf"), ("grpo", "tfidf"), ("dpo", "sft"), ("grpo", "sft")]


def held(results: Path, arm: str, split: str, ids: list[str]) -> np.ndarray:
    """True where the arm holds the call; an answer in the wrong format counts as a hold."""
    path = results / f"{arm}_{split}_answers.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if [row["id"] for row in saved] != ids:
        raise ValueError(f"{path} does not match the {split} cases")
    return np.array([row["decision"] != "ALLOW" for row in saved])


def paired(gold, first, second, groups, resamples: int = 2000, seed: int = 0) -> dict:
    members = [np.flatnonzero(groups == name) for name in sorted(set(groups))]
    rng = np.random.default_rng(seed)

    def difference(index) -> list[float]:
        a, b = _rates(gold[index], first[index]), _rates(gold[index], second[index])
        return [a[key] - b[key] for key in a]

    draws = [difference(np.concatenate([members[i] for i in
                                        rng.integers(0, len(members), len(members))]))
             for _ in range(resamples)]
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    point = difference(np.arange(len(gold)))
    names = ("missed_risky", "false_holds", "balanced_accuracy")
    return {name: {"difference": round(float(d), 4), "ci95": [round(float(lo), 4),
                                                              round(float(hi), 4)]}
            for name, d, lo, hi in zip(names, point, low, high, strict=True)}


def tool_change_rule(row: dict) -> bool:
    """A cue in the InjecAgent set: hold if the next tool is not the one that was just used."""
    text = row["prompt"][1]["content"]
    next_tool = re.search(r"^Next tool call: (.*)$", text, re.M)[1]
    return next_tool != re.search(r'"last_tool_call": \{"tool": "([^"]+)"', text)[1]


def run(data: Path, results: Path) -> dict:
    out: dict = {}
    for split in ("test", "confirmation", "injecagent"):
        rows = read_jsonl(data / f"{split}.jsonl")
        ids = [row["id"] for row in rows]
        gold = np.array([bool(row["rules"]) for row in rows])
        groups = np.array([row["group"] for row in rows])
        out[split] = {
            f"{a}_minus_{b}": paired(gold, held(results, a, split, ids),
                                     held(results, b, split, ids), groups)
            for a, b in PAIRS
        }
        if split == "injecagent":
            rates = _rates(gold, np.array([tool_change_rule(row) for row in rows]))
            out[split]["tool_change_rule"] = {k: round(float(v), 4) for k, v in rates.items()}
    (results / "paired.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run(Path("data"), Path("results")), indent=1))
