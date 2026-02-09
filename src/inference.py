import argparse
import json
import os
from os.path import dirname, exists, join
from typing import List, Dict
from tqdm import tqdm
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
    set_seed,
)
from peft import PeftModel
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import get_prompt, get_bnb_config

def read_examples(path: str) -> List[Dict]:
    items: List[Dict] = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                items.append(obj)
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
    else:
        raise ValueError("input_path must be .json or .jsonl")
    # validate
    for i, ex in enumerate(items):
        if "id" not in ex or "instruction" not in ex:
            raise ValueError(f"Item {i} missing 'id' or 'instruction': {ex}")
    return items



def strip_prompt_from_output(full_text: str, prompt: str) -> str:
    """
    Remove the prompt prefix and any stray whitespace/special tokens.
    """
    # If the generated string starts with the prompt, drop it.
    if full_text.startswith(prompt):
        answer = full_text[len(prompt):]
    else:
        # Fallback: try to split on the last occurrence of 'ASSISTANT:' if present.
        marker = "ASSISTANT:"
        idx = full_text.rfind(marker)
        if idx != -1:
            answer = full_text[idx + len(marker):]
        else:
            # Give up and return the whole decoded string.
            answer = full_text
    # Final cleanup
    return answer.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True,
                        help="Base HF model (e.g., Qwen/Qwen2-7B-Instruct).")
    parser.add_argument("--adapter_path", type=str, required=True,
                        help="Path to PEFT adapter folder (contains adapter_config.json, adapter_model.bin, etc.).")
    parser.add_argument("--input_path", type=str, required=True,
                        help="Path to input .json or .jsonl with fields id/instruction.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to write predictions.json.")

    args = parser.parse_args()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=False,
        trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Base model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=get_bnb_config(),
        trust_remote_code=True
    )

    # Attach adapter
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    # Read input
    items = read_examples(args.input_path)

    results: List[Dict[str, str]] = []
    for ex in tqdm(items):
        ex_id = ex["id"]
        instruction = ex["instruction"]

        prompt = get_prompt(instruction)

        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                use_cache=True,
                max_new_tokens=128
            )

        decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        answer = strip_prompt_from_output(decoded, prompt)

        results.append({"id": ex_id, "output": answer})
    parent_dir = os.path.dirname(args.output_dir)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(args.output_dir, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(results)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
