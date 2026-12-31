"""Extract contextual token embeddings from pretrained BERT."""
import torch
from transformers import AutoTokenizer, AutoModel

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

sentences = [
    "The bank approved the loan.",
    "We sat on the bank of the river."
]
inputs = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

# Last hidden state: (batch, sequence length, hidden dimension).
token_embeddings = outputs.last_hidden_state
attention_mask = inputs["attention_mask"].unsqueeze(-1)
sentence_embeddings = (token_embeddings * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)

print("Token embedding shape:", tuple(token_embeddings.shape))
print("Mean-pooled sentence embedding shape:", tuple(sentence_embeddings.shape))
print("First sentence vector preview:", sentence_embeddings[0, :10].numpy().round(3))
print("Second sentence vector preview:", sentence_embeddings[1, :10].numpy().round(3))
print("\nBERT produces contextual token vectors; the same word can have different vectors in different contexts.")
