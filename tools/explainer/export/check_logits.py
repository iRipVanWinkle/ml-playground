"""Compare PyTorch and ONNX Runtime next-token logits on real prompts of different lengths.

The export validator only uses a tiny dummy input, so it cannot catch length-dependent defects.
"""
import json, sys
import torch
from optimum.onnxruntime import ORTModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
torch_model = AutoModelForCausalLM.from_pretrained("outputs/merged-v4", dtype=torch.float32).eval()
ort_model = ORTModelForCausalLM.from_pretrained(sys.argv[1], use_cache=True)
rows = [json.loads(l) for l in open("../data/val.jsonl")][::30][:10]
for row in rows:
    prompt = tok.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        a = torch_model(**enc).logits[0, -1]
    b = ort_model(**enc).logits[0, -1]
    print("CHECK", enc["input_ids"].shape[1], "tokens, max|diff|", round((a - b).abs().max().item(), 4), "argmax equal", a.argmax().item() == b.argmax().item())
