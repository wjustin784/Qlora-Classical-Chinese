!bin/bash

#train qlora
python3 qlora.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --trust_remote_code True \
  --output_dir ./output/Qwen \
  --dataset data/train.json \
  --dataset_format get_prompt \
  --bf16 True \
  --do_train --do_eval \
  --max_steps 1000 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --source_max_len 384 --target_max_len 96 \
  --save_steps 200 --evaluation_strategy steps --eval_steps 200 \
  --lora_r 32 --lora_alpha 16 --lora_dropout 0.05 \
  --logging_steps 50


# train llama3
python3 qlora.py \
  --model_name_or_path yentinglin/Llama-3.1-Taiwan-8B \
  --trust_remote_code True \
  --output_dir ./output/Llama \
  --dataset data/train.json \
  --dataset_format get_prompt \
  --bf16 True \
  --do_train --do_eval \
  --max_steps 1000 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --source_max_len 384 --target_max_len 96 \
  --save_steps 200 --evaluation_strategy steps --eval_steps 200 \
  --lora_r 32 --lora_alpha 16 --lora_dropout 0.05 \
  --logging_steps 50
