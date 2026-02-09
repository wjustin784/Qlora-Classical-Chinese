from transformers import BitsAndBytesConfig
import torch

def get_bnb_config() -> BitsAndBytesConfig:
    '''Get the BitsAndBytesConfig.'''
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

# adapter
def get_prompt(instruction: str) -> str:
    return f"你是一個精通文言文與白話文的中文專家，以下是用戶和你之間的對話。你要對用戶的問題提供有用、詳細和精準的回答。USER: {instruction} ASSISTANT:"

# zero shot
# def get_prompt(instruction: str) -> str:
#     return f"{instruction}\n譯文："

# few shot
def get_prompt_few_shot(instruction, data, position):
    prompt = '舉例翻譯任務\n'
    few_shot = ''
    for i in range(-5,5):
        if position+i>0 and  position+i< len(data) and i!=0:
            few_shot += (f'{data[position+i]["instruction"]} 譯文:{data[position+i]["output"]}\n')
    prompt += few_shot
    prompt += '以下為翻譯任務,參考提供的範例執行任務\n'
    prompt += f'{instruction} 譯文:'
    return prompt