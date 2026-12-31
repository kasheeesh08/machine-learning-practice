"""Compare greedy decoding, temperature sampling, and top-k sampling."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL_NAME = "gpt2"
PROMPT = "A good machine learning project should"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer(PROMPT, return_tensors="pt")

def generate(label, **kwargs):
    set_seed(42)
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=45,
            pad_token_id=tokenizer.eos_token_id,
            **kwargs,
        )
    print(f"\n--- {label} ---")
    print(tokenizer.decode(ids[0], skip_special_tokens=True))

generate("Greedy decoding", do_sample=False)
generate("Temperature sampling (0.7)", do_sample=True, temperature=0.7)
generate("Top-k sampling (k=40)", do_sample=True, top_k=40, temperature=0.8)
