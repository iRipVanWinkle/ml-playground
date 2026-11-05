"""Greedy generation on val.jsonl with a student model; writes {id, text} rows for validate-cli."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hub id or local directory of the model.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "val.jsonl")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=520)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth row (matches verify-onnx.ts).")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    return parser.parse_args()


def row_id(meta: dict) -> str:
    return f"{meta['runId']}|{meta['audience']}|{meta['focus']}"


def main() -> None:
    args = parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(device).eval()

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    rows = rows[:: args.stride]
    if args.limit:
        rows = rows[: args.limit]
    # Longest prompts first keeps batches uniform and padding small.
    rows.sort(key=lambda row: len(row["messages"][1]["content"]), reverse=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with args.out.open("w") as out:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    row["messages"][:-1], tokenize=False, add_generation_prompt=True
                )
                for row in batch
            ]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            completions = generated[:, encoded["input_ids"].shape[1] :]
            for row, tokens in zip(batch, completions):
                text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                out.write(json.dumps({"id": row_id(row["meta"]), "text": text}) + "\n")
            out.flush()
            done = min(i + args.batch_size, len(rows))
            print(f"{done}/{len(rows)} {time.time() - start:.0f}s", flush=True)
            if device == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
