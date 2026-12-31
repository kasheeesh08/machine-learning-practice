"""Compare sparse count/TF-IDF features with dense Word2Vec document vectors."""
import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "the cat sits on the mat",
    "a kitten is sitting on a rug",
    "the dog plays in the garden",
    "a puppy runs outside in the garden",
    "the king lives in a palace",
    "the queen lives in a royal palace",
]
tokenized = [doc.lower().split() for doc in documents]

count = CountVectorizer()
bow = count.fit_transform(documents)
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(documents)

w2v = Word2Vec(
    sentences=tokenized * 30, vector_size=50, window=3,
    min_count=1, workers=1, sg=1, epochs=100, seed=42
)

def document_vector(tokens):
    vectors = [w2v.wv[word] for word in tokens if word in w2v.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(w2v.vector_size)

dense = np.vstack([document_vector(tokens) for tokens in tokenized])

print("Bag of Words shape:", bow.shape)
print("TF-IDF shape:", tfidf_matrix.shape)
print("Mean Word2Vec document-vector shape:", dense.shape)

query_index = 0
print("\nCosine similarity to document 1 (cat sentence):")
print("BoW:   ", np.round(cosine_similarity(bow[query_index], bow).ravel(), 3))
print("TF-IDF:", np.round(cosine_similarity(tfidf_matrix[query_index], tfidf_matrix).ravel(), 3))
print("Word2Vec mean:", np.round(cosine_similarity(dense[query_index:query_index+1], dense).ravel(), 3))
