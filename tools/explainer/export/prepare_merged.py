"""Make the merged model readable by the transformers 4.x that optimum-onnx pins.

transformers 5 stores the RoPE base under config["rope_parameters"]["rope_theta"]; 4.x only reads
the top-level "rope_theta" and silently falls back to 10000, which degrades the model without any error.
"""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.merged / "config.json").read_text())
    config["rope_theta"] = config["rope_parameters"]["rope_theta"]
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    for name in ["model.safetensors", "generation_config.json"]:
        target = args.out / name
        if not target.exists():
            os.symlink((args.merged / name).resolve(), target)
    print(f"rope_theta={config['rope_theta']} -> {args.out}")


if __name__ == "__main__":
    main()
