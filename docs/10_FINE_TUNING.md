# 10 — Fine-Tuning & SLM Customization

## Design Principle: RAG vs. Fine-Tuning
- **RAG** supplies **fresh, verifiable, changing financial facts** (revenues, margins, filings, citations).
- **Fine-tuning** teaches a compact **Small Language Model (SLM)** consistent **task behaviour**: JSON extraction, entity/event schemas, contradiction classification, query routing, and abstention formatting.

## Methods Covered
| Method | Role in Project | Compute Target |
|---|---|---|
| **SFT** | Primary instruction-tuning format (`messages` JSONL) | Colab Free T4 |
| **LoRA** | Parameter-efficient adapter (`r=16, alpha=32`) | Colab Free T4 |
| **QLoRA** | 4-bit NF4 double-quantized training (`BitsAndBytesConfig`) | Colab Free T4 |
| **Knowledge Distillation** | Optional future extension (teacher outputs → 0.5B student) | Colab Free T4 |

## Reproducible Workflow
1. **Locally (CPU-safe):** `python training/scripts/prepare_dataset.py` exports `train.jsonl`, `val.jsonl`, `test.jsonl`, and `manifest.json` with SHA-256 hashes and zero `group_id` leakage.
2. **Google Colab Free (T4 GPU):** Upload and run `notebooks/finetuning_colab.ipynb` (executes `training/scripts/train_lora.py`).
3. **Evaluation:** Score baseline vs. fine-tuned JSON predictions using `training/scripts/evaluate_model.py`.

## Honest Status
No fine-tuning GPU run has been executed locally on this 8 GB RAM CPU machine. Do **not** cite fabricated training metrics.
