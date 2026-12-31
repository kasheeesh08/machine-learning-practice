"""Run sentiment inference with a BERT model fine-tuned on SST-2."""
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="textattack/bert-base-uncased-SST-2"
)
examples = [
    "The movie was beautifully written and genuinely moving.",
    "The plot was dull and the acting was disappointing.",
    "The service was okay, but nothing special."
]
for text in examples:
    print("\nText:", text)
    print("Prediction:", classifier(text, truncation=True)[0])
