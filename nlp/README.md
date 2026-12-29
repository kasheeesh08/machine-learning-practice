# Natural Language Processing (NLP) — Practice

Four beginner-friendly exercises covering text preprocessing, tokenization, Bag of Words, TF-IDF, and text classification.

## Setup

Activate your repository's virtual environment and install:

```powershell
python -m pip install numpy pandas scikit-learn matplotlib
```

No external text corpus is required. The exercises use small example sentences so they run without downloading datasets.

## Run exercises from the repository root

```powershell
python .\nlp\exercises\01_text_preprocessing_and_tokenization.py
python .\nlp\exercises\02_bag_of_words.py
python .\nlp\exercises\03_tfidf_vectorization.py
python .\nlp\exercises\04_text_classification_pipeline.py
```

## Learning objectives

1. Clean text, lowercase it, remove punctuation and split it into tokens.
2. Convert documents into word-count vectors using `CountVectorizer`.
3. Understand TF-IDF as a weighting scheme that reduces the influence of terms common across documents.
4. Build a scikit-learn pipeline that combines TF-IDF and Logistic Regression for binary sentiment classification.

## Important notes

- The sentiment dataset is a tiny illustrative dataset written into the script, not a representative benchmark. Its accuracy should not be treated as evidence of real-world performance.
- Tokenization and preprocessing choices depend on the task and language. Removing punctuation or stop words can sometimes remove useful information, especially negation such as “not”.
- Fit vectorizers only on training data when evaluating a model. The scikit-learn pipeline handles this correctly during `fit` and `predict`.
