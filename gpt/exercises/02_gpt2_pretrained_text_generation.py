"""Generate text with a pretrained GPT-2 causal language model."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "gpt2"
PROMPT = "Artificial intelligence is changing the way"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()

# GPT-2 uses the end-of-text token as its padding token for batched generation.
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer(PROMPT, return_tensors="pt")

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=True,
        temperature=0.8,
        top_k=40,
        pad_token_id=tokenizer.eos_token_id,
    )

print("Prompt:", PROMPT)
print("\nGenerated text:\n")
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
