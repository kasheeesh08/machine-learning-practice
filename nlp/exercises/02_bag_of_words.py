"""Create and inspect Bag-of-Words feature vectors."""
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "I love this movie",
    "This movie is wonderful",
    "I dislike this movie",
    "The movie was boring",
    "I love wonderful stories",
    "Boring stories make me sleepy",
]

vectorizer = CountVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(corpus)
print("Vocabulary:", vectorizer.get_feature_names_out().tolist())
print("\nDocument-term matrix:\n", matrix.toarray())
print("\nFeature vector for first document:", matrix.toarray()[0])
