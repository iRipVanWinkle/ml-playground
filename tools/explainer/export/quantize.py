"""Quantize the exported fp32 ONNX model into the file names Transformers.js expects.

Transformers.js maps dtype "q4" to onnx/model_q4.onnx and dtype "q8" to onnx/model_quantized.onnx.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", type=Path, required=True, help="Directory produced by optimum-cli export onnx.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Directory holding the tokenizer files.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=["q4", "q8"], default=None)
    parser.add_argument("--quantize-lm-head", action="store_true", help="Off by default: the tied output head is the most sensitive layer.")
    parser.add_argument("--q4-asymmetric", action="store_true")
    parser.add_argument("--q4-block-size", type=int, default=32)
    parser.add_argument("--q8-per-tensor", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    onnx_dir = args.out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    source = args.fp32 / "model.onnx"

    for name in ["config.json", "generation_config.json"]:
        shutil.copy(args.fp32 / name, args.out / name)
    for name in TOKENIZER_FILES:
        if (args.tokenizer / name).exists():
            shutil.copy(args.tokenizer / name, args.out / name)

    # transformers 5 saves the chat template as chat_template.jinja, but Transformers.js only reads
    # the "chat_template" key of tokenizer_config.json.
    template_file = args.out / "chat_template.jinja"
    config_file = args.out / "tokenizer_config.json"
    tokenizer_config = json.loads(config_file.read_text())
    if "chat_template" not in tokenizer_config and template_file.exists():
        tokenizer_config["chat_template"] = template_file.read_text()
        config_file.write_text(json.dumps(tokenizer_config, indent=2, ensure_ascii=False))

    exclude = [] if args.quantize_lm_head else ["/lm_head/MatMul"]

    if args.only in (None, "q8"):
        # q8: dynamic 8-bit weights.
        quantize_dynamic(
            source,
            onnx_dir / "model_quantized.onnx",
            weight_type=QuantType.QUInt8,
            per_channel=not args.q8_per_tensor,
            nodes_to_exclude=exclude,
        )

    if args.only in (None, "q4"):
        # q4: 4-bit block-quantized MatMulNBits, the operator onnxruntime-web runs on WASM and WebGPU.
        quantizer = MatMulNBitsQuantizer(
            onnx.load(source),
            bits=4,
            block_size=args.q4_block_size,
            is_symmetric=not args.q4_asymmetric,
            nodes_to_exclude=exclude,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(onnx_dir / "model_q4.onnx"), use_external_data_format=False)

    for path in sorted(onnx_dir.glob("*.onnx")):
        print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
