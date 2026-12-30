"""CPU-safe script to generate versioned SFT/LoRA JSONL datasets & SHA-256 manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from investment_research.fine_tuning.dataset import build_sft_dataset


def main() -> None:
    manifest = build_sft_dataset(str(ROOT / "training" / "datasets"))
    print("Dataset prepared successfully:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
