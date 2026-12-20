import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv(
    "43-random-forest/reference/heart.csv"
)

X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=500,
    oob_score=True,
    bootstrap=True,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("OOB Score:", model.oob_score_)
print("Test Accuracy:", accuracy_score(y_test, predictions))