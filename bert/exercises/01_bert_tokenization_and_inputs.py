"""Inspect how BERT tokenizes text and builds model inputs."""
from transformers import AutoTokenizer

name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
text = "Transformers help models understand relationships between words."

encoded = tokenizer(text, return_tensors="pt")
tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])

print("Original text:", text)
print("Tokens:", tokens)
print("Input IDs:", encoded["input_ids"][0].tolist())
print("Attention mask:", encoded["attention_mask"][0].tolist())
print("Special tokens:", tokenizer.special_tokens_map)
