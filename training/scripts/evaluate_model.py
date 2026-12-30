"""JSON validity and exact-key evaluation harness for baseline vs. fine-tuned SLMs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def score_json_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure JSON parse validity and key overlap without inventing model outputs."""
    total = len(records)
    valid_json = 0
    key_matches: list[float] = []
    for rec in records:
        expected = rec.get("expected", {})
        raw_pred = rec.get("prediction", "")
        try:
            parsed = json.loads(raw_pred) if isinstance(raw_pred, str) else raw_pred
            if not isinstance(parsed, dict):
                continue
            valid_json += 1
            exp_keys = set(expected.keys())
            if exp_keys:
                key_matches.append(len(exp_keys & set(parsed.keys())) / len(exp_keys))
        except Exception:
            continue
    return {
        "total": total,
        "json_validity_rate": round(valid_json / max(1, total), 4),
        "avg_key_recall": round(sum(key_matches) / max(1, len(key_matches)), 4),
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python training/scripts/evaluate_model.py <predictions.jsonl>")
        return
    path = Path(sys.argv[1])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(score_json_predictions(rows), indent=2))


if __name__ == "__main__":
    main()
