"""LoRA fine-tune of the run-explainer student on the teacher-generated chat data."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "run1")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint directory to resume from, or 'auto' for the latest one in the output directory.",
    )
    parser.add_argument("--max-steps", type=int, default=-1, help="Smoke test: stop after N steps.")
    parser.add_argument("--limit", type=int, default=None, help="Smoke test: use only N rows per split.")
    return parser.parse_args()


class ReleaseMpsCache(TrainerCallback):
    """MPS keeps growing past physical RAM during long runs and starts swapping, so free it every step."""

    def on_step_end(self, args, state, control, **kwargs):
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def load_split(name: str, limit: int | None) -> Dataset:
    rows = [json.loads(line) for line in (DATA_DIR / f"{name}.jsonl").read_text().splitlines()]
    if limit:
        rows = rows[:limit]
    # Prompt/completion keeps the loss on the assistant turn only, without needing
    # {% generation %} markers that the SmolLM2 chat template lacks.
    return Dataset.from_list(
        [
            {"prompt": row["messages"][:-1], "completion": [row["messages"][-1]]}
            for row in rows
        ]
    )


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = parse_args()
    device = pick_device()
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    config = SFTConfig(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=load_split("train", args.limit),
        eval_dataset=load_split("val", args.limit),
        processing_class=tokenizer,
        peft_config=lora,
        callbacks=[ReleaseMpsCache()],
    )
    resume = True if args.resume == "auto" else args.resume
    trainer.train(resume_from_checkpoint=resume)

    adapter_dir = args.output / "adapter"
    trainer.save_model(str(adapter_dir))
    (args.output / "train-config.json").write_text(
        json.dumps({**vars(args), "output": str(args.output), "device": device}, indent=2)
    )

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged_dir = args.output / "merged"
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"merged model saved to {merged_dir}")


if __name__ == "__main__":
    main()
