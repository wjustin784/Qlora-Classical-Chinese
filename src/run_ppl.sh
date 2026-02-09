#!bin/bash

# #run with adapter
python ppl.py \
    --base_model_path Qwen/Qwen3-4B \
    --peft_path output/Qwen/checkpoint-1000 \
    --test_data_path data/public_test.json \

#run zero shot
python ppl.py \
    --base_model_path Qwen/Qwen3-4B \
    --test_data_path data/public_test.json \

#run few shot
python ppl.py \
    --base_model_path Qwen/Qwen3-4B \
    --test_data_path data/public_test.json \
    --few_shot 