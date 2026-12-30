"""Reproducible SFT + LoRA / QLoRA training script for Google Colab Free (T4 GPU).

Install optional dependencies first:
    pip install transformers datasets peft trl accelerate bitsandbytes pyyaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a compact financial SLM with LoRA/QLoRA.")
    parser.add_argument("--config", default="training/configs/sft_lora_qwen_colab.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    # Lazy imports so local CPU environments can inspect this script cleanly
    import torch  # type: ignore[import-not-found]
    from datasets import load_dataset  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Run this script on Google Colab Free (T4 GPU) — "
            "do not run QLoRA training on an 8 GB RAM CPU laptop."
        )

    model_name = cfg["model"]["base_model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if cfg["model"].get("use_4bit_qlora", False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(**cfg["lora"])

    dataset = load_dataset(
        "json",
        data_files={
            "train": cfg["data"]["train_path"],
            "validation": cfg["data"]["val_path"],
        },
    )

    def _format_row(example: dict) -> dict:
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    dataset = dataset.map(_format_row)

    tr = cfg["training"]
    sft_args = SFTConfig(
        output_dir=tr["output_dir"],
        num_train_epochs=tr["num_train_epochs"],
        per_device_train_batch_size=tr["per_device_train_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"],
        lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_ratio=tr["warmup_ratio"],
        logging_steps=tr["logging_steps"],
        save_strategy=tr["save_strategy"],
        fp16=tr["fp16"],
        seed=tr["seed"],
        max_seq_length=cfg["model"]["max_seq_length"],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_cfg,
    )

    result = trainer.train()
    out_dir = Path(tr["output_dir"])
    trainer.save_model(str(out_dir / "final_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_adapter"))

    metrics_path = out_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    print(f"Saved adapter & metrics to {out_dir}")


if __name__ == "__main__":
    main()
