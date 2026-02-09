import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from peft import PeftModel
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import  get_prompt, get_bnb_config, get_prompt_few_shot
import argparse


def perplexity(
    model,
    tokenizer,
    data,
    max_length=2048,
):
    data_size = len(data)
    if args.few_shot:
        instructions = [get_prompt_few_shot(x["instruction"], data, i) for i, x in enumerate(data)]
    else:
        instructions = [get_prompt(x["instruction"]) for x in data]

    outputs = [x["output"] for x in data]

    # Tokenize data
    tokenized_instructions = tokenizer(instructions, add_special_tokens=False)
    tokenized_outputs = tokenizer(outputs, add_special_tokens=False)
    output_masks = []

    # Format data
    for i in range(data_size):
        instruction_input_ids = [tokenizer.bos_token_id] + tokenized_instructions[
            "input_ids"
        ][i]
        output_input_ids = tokenized_outputs["input_ids"][i] + [tokenizer.eos_token_id]
        tokenized_instructions["input_ids"][i] = (
            instruction_input_ids + output_input_ids
        )
        tokenized_instructions["attention_mask"][i] = [1] * len(
            tokenized_instructions["input_ids"][i]
        )
        output_mask = [0] * len(instruction_input_ids) + [1] * len(output_input_ids)

        tokenized_instructions["input_ids"][i] = torch.tensor(
            tokenized_instructions["input_ids"][i][:max_length]
        )
        tokenized_instructions["attention_mask"][i] = torch.tensor(
            tokenized_instructions["attention_mask"][i][:max_length]
        )
        output_mask = torch.tensor(output_mask[:max_length])
        output_masks.append(output_mask)

    # Calculate ppl
    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    for i in tqdm(range(data_size)):
        input_ids = tokenized_instructions["input_ids"][i].unsqueeze(0).cuda()
        attn_mask = tokenized_instructions["attention_mask"][i].unsqueeze(0).cuda()
        output_mask = output_masks[i].unsqueeze(0).cuda()
        label = input_ids

        with torch.no_grad():
            out_logits = model(input_ids, attention_mask=attn_mask).logits

        shift_logits = out_logits[..., :-1, :].contiguous().cuda()
        shift_label = label[..., 1:].contiguous()
        shift_output_mask = output_mask[..., 1:].contiguous()
        perplexity_batch = torch.exp(
            (
                loss_fct(shift_logits.transpose(1, 2), shift_label) * shift_output_mask
            ).sum(1)
            / shift_output_mask.sum(1)
        )
        ppls += perplexity_batch.tolist()
    return {"perplexities": ppls, "mean_perplexity": np.mean(ppls)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="Qwen/Qwen3-4B",
        help="The path to the base model." "",
    )
    parser.add_argument(
        "--peft_path",
        type=str,
        required=False,
        help="Path to the saved PEFT checkpoint.",
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default="",
        required=True,
        help="Path to test data.",
    )
    parser.add_argument(
        "--few_shot",
        action="store_true",
        help="Enable few-shot strategies",
    )
    args = parser.parse_args()

    # Load model
    bnb_config = get_bnb_config()

    if args.base_model_path:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            dtype=torch.bfloat16,
            quantization_config=bnb_config,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        if tokenizer.bos_token_id is None:
            tokenizer.bos_token_id = tokenizer.eos_token_id
    else:
        model_name = "Qwen/Qwen3-4B"
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, quantization_config=bnb_config
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        if tokenizer.bos_token_id is None:
            tokenizer.bos_token_id = tokenizer.eos_token_id

    # Load LoRA
    if args.peft_path is not None:
        model = PeftModel.from_pretrained(model, args.peft_path)

    with open(args.test_data_path, "r") as f:
        data = json.load(f)

    model.eval()
    ppl = perplexity(model, tokenizer, data)
    print("Mean perplexity:", ppl["mean_perplexity"])
