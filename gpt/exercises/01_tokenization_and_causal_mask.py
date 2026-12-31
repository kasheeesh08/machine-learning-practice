"""Inspect GPT-2 tokenization and the causal attention mask."""
import numpy as np
from transformers import AutoTokenizer

MODEL_NAME = "gpt2"
text = "Machine learning helps computers learn patterns."

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoded = tokenizer(text, return_tensors="pt")
input_ids = encoded["input_ids"][0]

print("Input text:", text)
print("\nToken IDs:", input_ids.tolist())
print("Tokens:", tokenizer.convert_ids_to_tokens(input_ids.tolist()))
print("Decoded:", tokenizer.decode(input_ids))

length = len(input_ids)
causal_mask = np.tril(np.ones((length, length), dtype=int))
print("\nCausal mask (1 = allowed to attend, 0 = blocked):")
print(causal_mask)

print("\nInterpretation: token at position i can attend only to positions <= i.")
