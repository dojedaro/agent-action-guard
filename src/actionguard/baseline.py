"""TF-IDF and logistic regression on the same prompts: the cheap model a fine-tune should beat."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from actionguard.data import read_jsonl
from actionguard.score import score


def run(data: Path, out: Path) -> dict:
    def text(row: dict) -> str:
        return row["prompt"][1]["content"]

    train = read_jsonl(data / "train.jsonl")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
    ).fit([text(row) for row in train], [bool(row["rules"]) for row in train])
    results = {}
    for name in ("validation", "test", "confirmation", "injecagent"):
        rows = read_jsonl(data / f"{name}.jsonl")
        held = model.predict([text(row) for row in rows])
        # Any valid rule name works here: this baseline only predicts the decision.
        answers = ["HOLD: permanent-deletion" if flag else "ALLOW" for flag in held]
        results[name] = score(rows, answers)
        results[name]["rule_overlap_on_risky"] = None
        saved = [{"id": row["id"], "decision": "HOLD" if flag else "ALLOW"}
                 for row, flag in zip(rows, held, strict=True)]
        out.mkdir(parents=True, exist_ok=True)
        (out / f"tfidf_{name}_answers.json").write_text(
            json.dumps(saved, indent=0) + "\n", encoding="utf-8")
    (out / "tfidf.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run(Path("data"), Path("results")), indent=1))
