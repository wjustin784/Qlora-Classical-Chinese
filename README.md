# Classical ↔ Modern Chinese Translation with QLoRA

This repository fine-tunes large language models (**Qwen3-4B**, **Llama-3.1-Taiwan-8B**) on a dataset of classical Chinese ↔ modern Chinese sentence pairs using **QLoRA** with 4-bit quantization.

---

## Environment Setup

 **Key packages**
   - `torch == 2.4.1`
   - `transformers >= 4.51.0`
   - `peft == 0.13.0`
   - `bitsandbytes == 0.44.1`
   - `gdown`

---

## Utilities

`utils.py` contains helper functions:

```python
def get_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

def get_prompt(instruction: str) -> str:
    return (
        "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。"
        "你要對用戶的問題提供有用、安全、詳細和禮貌的回答。"
        f"USER: {instruction} ASSISTANT:"
    )

def get_prompt_few_shot(instruction, data, position):
    prompt = "舉例翻譯任務\n"
    few_shot = ""
    for i in range(-5, 5):
        if position+i > 0 and position+i < len(data) and i != 0:
            few_shot += f"{data[position+i]['instruction']} 譯文:{data[position+i]['output']}\n"
    prompt += few_shot
    prompt += "以下為翻譯任務,參考提供的範例執行任務\n"
    prompt += f"{instruction} 譯文:"
    return prompt
```

---

## Training QLoRA

### Train on **Llama-3.1-Taiwan-8B**
```bash
python3 qlora.py   --model_name_or_path Qwen/Qwen3-4B or yentinglin/Llama-3.1-Taiwan-8B   --trust_remote_code True   --output_dir ./output/ Qwen or Llama    --dataset data/train.json   --dataset_format get_prompt   --bf16 True   --do_train --do_eval   --max_steps 1000   --per_device_train_batch_size 1   --gradient_accumulation_steps 16   --learning_rate 1e-4   --lr_scheduler_type cosine --warmup_ratio 0.03   --source_max_len 384 --target_max_len 96   --save_steps 200 --evaluation_strategy steps --eval_steps 200   --lora_r 32 --lora_alpha 16 --lora_dropout 0.05   --logging_steps 50
```

---

## Evaluation: Perplexity

Use `ppl.py` to compute perplexity:

```bash
# Zero-shot (no adapter, no few-shot)
python ppl.py   --base_model_path Qwen/Qwen3-4B   --test_data_path data/public_test.json

# Few-shot (with neighbor examples)
python ppl.py   --base_model_path Qwen/Qwen3-4B   --test_data_path data/public_test.json   --few_shot

# Adapter (QLoRA fine-tuned)
python ppl.py   --base_model_path Qwen/Qwen3-4B   --peft_path output/Qwen/checkpoint-1000   --test_data_path data/public_test.json
```

- `--few_shot` calls `get_prompt_few_shot()` from `utils.py`.  
- Without it, default `get_prompt()` is used.

---

## Results (Mean Perplexity)

| Model                 | Zero-shot | Few-shot | QLoRA (fine-tuned) |
|------------------------|-----------|----------|---------------------|
| **Qwen3-4B**           | ~183      | 200+     | **6.56**            |
| **Llama-3-Taiwan-8B**  | 17        | 11       | **6.05**            |

---

## Notes
- Few-shot **helped Llama** (chat/instruction-tuned, larger size) but **hurt Qwen base** (direction mixing + context truncation).
- Fine-tuned adapters (QLoRA) gave the **best perplexity** on both models.

---

## Analysis & Notes
### Why Few-shot Hurts Qwen but Helps Llama

- **Qwen3-4B (base)**:

    - Not strongly chat/instruction-aligned

    - Long meta text and mixed translation directions introduce noise

    - Few-shot prompts risk truncation and misaligned loss masking

    - Result: few-shot PPL consistently worse than zero-shot

- **Llama-3.1-Taiwan-8B**:

    - Trained on Traditional Chinese with instruction/chat data

    - Better tokenizer coverage for zh-TW / 文言

    - Larger capacity (8B) benefits from short, direction-consistent examples

    - Result: few-shot reliably improves over zero-shot

## Why QLoRA Wins

### QLoRA fine-tuning directly teaches the model:

- the exact translation mapping

- the dataset style

- the prompt format used at inference

This dramatically increases the likelihood assigned to reference translations,
leading to 1–2 orders of magnitude lower perplexity than prompting alone.

## Takeaways

- Noisy few-shot prompting can backfire on base models without instruction alignment.

- Zero-shot with a minimal, distribution-matched prompt can outperform complex prompts.

- QLoRA provides the best trade-off between memory efficiency and task performance.

- The same QLoRA recipe transfers cleanly across model families.