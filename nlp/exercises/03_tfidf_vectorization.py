"""Compare raw word counts with TF-IDF weights."""
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

corpus = [
    "the movie was excellent and the acting was excellent",
    "the movie was boring and the story was boring",
    "excellent acting can make a movie memorable",
    "the story and acting were both memorable",
]

count = CountVectorizer(stop_words="english")
tfidf = TfidfVectorizer(stop_words="english")
count_matrix = count.fit_transform(corpus)
tfidf_matrix = tfidf.fit_transform(corpus)

print("Count vocabulary:", count.get_feature_names_out().tolist())
print("\nCount matrix:\n", count_matrix.toarray())
print("\nTF-IDF vocabulary:", tfidf.get_feature_names_out().tolist())
print("\nTF-IDF matrix (rounded):\n", tfidf_matrix.toarray().round(3))
