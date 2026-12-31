"""Use BERT's masked-language-model head to predict a missing word."""
from transformers import pipeline

fill_mask = pipeline("fill-mask", model="bert-base-uncased")
sentences = [
    "The capital of France is [MASK].",
    "Machine learning models learn patterns from [MASK].",
    "A Transformer uses self [MASK] to relate tokens."
]
for sentence in sentences:
    print("\nInput:", sentence)
    for result in fill_mask(sentence, top_k=5):
        print(f"{result['token_str']:>12s}  score={result['score']:.4f}")
