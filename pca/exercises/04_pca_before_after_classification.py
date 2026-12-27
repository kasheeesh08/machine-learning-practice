from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scaling is fitted only on training data through each pipeline.
models = {
    "Without PCA": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)
    ),
    "PCA (95% variance)": make_pipeline(
        StandardScaler(), PCA(n_components=0.95),
        LogisticRegression(max_iter=5000, random_state=42)
    ),
    "PCA (2 components)": make_pipeline(
        StandardScaler(), PCA(n_components=2),
        LogisticRegression(max_iter=5000, random_state=42)
    ),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"{name}: accuracy={accuracy:.4f}")
    if "PCA" in name:
        pca_step = model.named_steps["pca"]
        print("  Number of components:", pca_step.n_components_)
        print("  Explained variance retained:", f"{pca_step.explained_variance_ratio_.sum():.4f}")
