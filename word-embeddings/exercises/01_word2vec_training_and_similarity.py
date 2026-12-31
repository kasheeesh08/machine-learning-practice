"""Train Word2Vec on a tiny corpus and inspect word similarities."""
from gensim.models import Word2Vec

sentences = [
    ["king", "queen", "royal", "palace"],
    ["king", "prince", "royal", "crown"],
    ["queen", "princess", "royal", "crown"],
    ["cat", "kitten", "pet", "animal"],
    ["dog", "puppy", "pet", "animal"],
    ["cat", "dog", "pet", "animal"],
] * 30

model = Word2Vec(
    sentences=sentences, vector_size=50, window=3,
    min_count=1, workers=1, sg=1, epochs=100, seed=42
)
print("Vector for 'king':", model.wv["king"][:8])
print("Words similar to 'king':", model.wv.most_similar("king", topn=5))
print("Similarity king/queen:", model.wv.similarity("king", "queen"))
model.save("word2vec_toy.model")
