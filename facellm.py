import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig
)

MODEL_ID = "Idiap/FaceLLM-8B"

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    subfolder="model",
    trust_remote_code=True
)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

print("Carregando modelo")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    subfolder="model",
    trust_remote_code=True,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True
)

model.eval()

print("Modelo carregado")

IMAGE_PATH = "face.jpg"

prompt = """
Analyze this face in detail.
Describe:
- facial expression
- estimated age range
- visible facial attributes
- head pose
- emotions
"""

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": IMAGE_PATH
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
)

inputs = {
    k: v.to(model.device)
    for k, v in inputs.items()
}

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        temperature=0.0
    )

response = processor.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print("\nResposta:")
print("=" * 80)
print(response)
print("=" * 80)