"""Explore pretrained GloVe vectors using gensim-data."""
import gensim.downloader as api

print("Downloading/loading GloVe 50-dimensional vectors (first run may take time)...")
vectors = api.load("glove-wiki-gigaword-50")

for word in ["computer", "king", "queen", "paris"]:
    print(f"\nVector preview for {word}:", vectors[word][:8])

print("\nWords similar to computer:")
for word, score in vectors.most_similar("computer", topn=5):
    print(f"{word:15s} {score:.3f}")

print("\nSimilarity king/queen:", round(vectors.similarity("king", "queen"), 3))
