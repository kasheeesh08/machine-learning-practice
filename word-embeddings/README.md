# Word Embeddings

Additional ML practice after the introductory NLP topic.

## Exercises
1. Train Word2Vec and inspect vector similarity.
2. Explore pretrained GloVe vectors.
3. Train FastText and inspect subword representations.
4. Compare Bag of Words, TF-IDF, and mean Word2Vec document vectors.

## Setup
Activate the repository's `.venv`, then install:

```powershell
python -m pip install numpy scipy scikit-learn gensim
```

## Run
Run each script from the repository root, for example:

```powershell
python .\word-embeddings\exercises\01_word2vec_training_and_similarity.py
```

Exercise 2 downloads pretrained GloVe vectors on first run and requires internet access.
The toy corpora in exercises 1 and 3 are deliberately small for learning; their similarity
results are demonstrations, not reliable linguistic benchmarks.

## Key ideas
- Word2Vec learns dense word vectors from context.
- GloVe uses global word co-occurrence statistics.
- FastText represents words using character n-grams, helping with rare or unseen forms.
- A mean of word vectors is a simple document representation, but it loses word order.
