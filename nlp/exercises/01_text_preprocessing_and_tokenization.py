"""Basic text cleaning and tokenization without external corpus downloads."""
import re

texts = [
    "I LOVE this movie!!! It was amazing.",
    "The product was not good... I regret buying it.",
    "NLP is interesting, and NLP is useful!",
]


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


for original in texts:
    cleaned = clean_text(original)
    tokens = cleaned.split()
    print(f"Original: {original}\nCleaned:  {cleaned}\nTokens:   {tokens}\n")
