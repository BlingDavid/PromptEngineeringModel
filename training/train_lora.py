"""QLoRA / LoRA fine-tuning recipe for PromptArchitect (SFT + DPO via PEFT & TRL)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_config(config_path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except ImportError:
        # Lightweight key: value YAML subset parser for dry-run environments without PyYAML.
        cfg: dict = {}
        for line in config_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, val = stripped.split(":", 1)
            val = val.strip().strip('"').strip("'")
            if val.lower() in ("true", "false"):
                cfg[key.strip()] = val.lower() == "true"
            else:
                try:
                    cfg[key.strip()] = int(val)
                except ValueError:
                    try:
                        cfg[key.strip()] = float(val)
                    except ValueError:
                        cfg[key.strip()] = val
        return cfg
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def validate_dataset(path: Path, stage: str) -> int:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python training/generate_dataset.py` first."
        )
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            row = json.loads(line)
            if stage == "sft":
                assert "messages" in row and len(row["messages"]) == 3, f"Invalid SFT row {idx}"
            else:
                assert all(k in row for k in ("prompt", "chosen", "rejected")), f"Invalid DPO row {idx}"
            count += 1
    return count


def run_training(config: dict, dataset_path: Path, stage: str, output_dir: Path, dry_run: bool) -> None:
    num_rows = validate_dataset(dataset_path, stage)
    print(f"[PromptArchitect Trainer] Stage={stage} | Dataset={dataset_path} ({num_rows} rows)")
    print(f"[PromptArchitect Trainer] Base Model={config['base_model']} | Output={output_dir}")

    if dry_run:
        print("[PromptArchitect Trainer] Dry-run verification passed. Ready for GPU execution.")
        return

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies missing. Install with: `pip install -e '.[train]'`"
        ) from exc

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(config.get("load_in_4bit", True)),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=int(config.get("lora_r", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        lora_dropout=float(config.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    output_dir.mkdir(parents=True, exist_ok=True)

    if stage == "sft":
        model = get_peft_model(model, lora_config)
        training_args = SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=int(config.get("num_epochs", 3)),
            per_device_train_batch_size=int(config.get("batch_size", 2)),
            gradient_accumulation_steps=int(config.get("grad_accum_steps", 4)),
            learning_rate=float(config.get("learning_rate", 2e-4)),
            logging_steps=5,
            save_strategy="epoch",
            bf16=torch.cuda.is_bf16_supported(),
            max_seq_length=int(config.get("max_seq_length", 2048)),
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
        trainer.train()
    else:
        dpo_args = DPOConfig(
            output_dir=str(output_dir),
            num_train_epochs=int(config.get("dpo_epochs", 2)),
            per_device_train_batch_size=int(config.get("batch_size", 2)),
            gradient_accumulation_steps=int(config.get("grad_accum_steps", 4)),
            learning_rate=float(config.get("dpo_learning_rate", 5e-5)),
            beta=float(config.get("dpo_beta", 0.1)),
            logging_steps=5,
            save_strategy="epoch",
            bf16=torch.cuda.is_bf16_supported(),
        )
        trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=lora_config,
        )
        trainer.train()

    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "adapter"))
    print(f"[PromptArchitect Trainer] Saved LoRA adapter to {output_dir / 'adapter'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune PromptArchitect via QLoRA SFT or DPO.")
    parser.add_argument("--config", type=Path, default=Path("training/configs/qlora_8b.yaml"))
    parser.add_argument("--stage", choices=("sft", "dpo"), default="sft")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/prompt-architect-lora"))
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without GPU.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = args.dataset or Path(
        "training/data/sft_dataset.jsonl" if args.stage == "sft" else "training/data/dpo_dataset.jsonl"
    )
    run_training(cfg, dataset, args.stage, args.output_dir, args.dry_run)


if __name__ == "__main__":
    main()
