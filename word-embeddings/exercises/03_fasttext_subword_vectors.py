"""Train FastText and demonstrate subword-based representations."""
from gensim.models import FastText

sentences = [
    ["play", "player", "playing", "played", "game"],
    ["walk", "walker", "walking", "walked", "run"],
    ["teach", "teacher", "teaching", "taught", "school"],
    ["read", "reader", "reading", "book", "books"],
] * 40

model = FastText(
    sentences=sentences, vector_size=40, window=3,
    min_count=1, workers=1, sg=1, epochs=80, seed=42
)
print("Known word similarity (play/player):", model.wv.similarity("play", "player"))
print("Vector for known word 'playing':", model.wv["playing"][:8])
# FastText can construct vectors for unseen words from character n-grams.
print("Vector for unseen word 'playfulness':", model.wv["playfulness"][:8])
print("Nearest words to 'teacher':", model.wv.most_similar("teacher", topn=5))
