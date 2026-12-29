"""Train a small sentiment classifier using a TF-IDF + Logistic Regression pipeline."""
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

positive = [
    "I loved the movie", "This film was fantastic", "Amazing story and great acting",
    "The product works perfectly", "Very happy with this purchase", "Excellent quality and service",
    "What a wonderful experience", "The food tasted delicious", "I highly recommend it",
    "Brilliant performance", "Really enjoyable and entertaining", "Everything was excellent",
    "The delivery was quick and smooth", "I am pleased with the result", "Superb movie with a great cast",
    "Beautiful design and reliable product", "Friendly staff and lovely atmosphere", "It exceeded my expectations",
    "A great experience from start to finish", "I would happily buy this again",
]
negative = [
    "I hated the movie", "This film was terrible", "Awful story and poor acting",
    "The product broke immediately", "Very unhappy with this purchase", "Poor quality and bad service",
    "What a horrible experience", "The food tasted awful", "I do not recommend it",
    "Disappointing performance", "Boring and not entertaining", "Everything was terrible",
    "The delivery was late and messy", "I regret this purchase", "A bad movie with a weak cast",
    "Cheap design and unreliable product", "Rude staff and unpleasant atmosphere", "It failed my expectations",
    "A frustrating experience from start to finish", "I would never buy this again",
]

texts = positive + negative
labels = [1] * len(positive) + [0] * len(negative)
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
print("\nConfusion matrix:\n", confusion_matrix(y_test, predictions))
print("\nClassification report:\n", classification_report(y_test, predictions, target_names=["negative", "positive"], zero_division=0))

for sentence in ["The movie was wonderful", "The service was awful"]:
    prediction = model.predict([sentence])[0]
    probability = model.predict_proba([sentence])[0].max()
    print(f"{sentence!r} -> {'positive' if prediction else 'negative'} ({probability:.2f})")
