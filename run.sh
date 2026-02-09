#!bin/bash

python src/inference.py \
    --model_name_or_path $1 \
    --adapter_path $2 \
    --input_path $3 \
    --output_dir $4 \
    
