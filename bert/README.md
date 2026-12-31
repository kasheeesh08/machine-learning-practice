# BERT (Bidirectional Encoder Representations from Transformers)

Additional ML practice after the Transformer topic. These are original learning
exercises, not claimed to be official CampusX source exercises.

## Exercises
1. Inspect BERT tokenization, special tokens, input IDs, and attention masks.
2. Use BERT's masked-language-model head to predict masked words.
3. Run sentiment classification with a BERT model fine-tuned on SST-2.
4. Extract contextual token and sentence embeddings from pretrained BERT.

## Install
Activate the repository `.venv`, then install:

```powershell
python -m pip install torch transformers
```

## Run from repository root

```powershell
python .\bert\exercises\01_bert_tokenization_and_inputs.py
python .\bert\exercises\02_bert_masked_language_modeling.py
python .\bert\exercises\03_bert_sentiment_classification.py
python .\bert\exercises\04_extract_bert_embeddings.py
```

The first run downloads model/tokenizer files from Hugging Face. Internet access is
required. Model downloads can be large and inference speed depends on hardware.

## Key concepts
- BERT is an encoder-only Transformer pretrained using bidirectional context.
- Masked Language Modeling (MLM) trains the model to predict masked tokens.
- BERT uses special tokens such as [CLS] and [SEP].
- Attention masks distinguish real tokens from padding.
- Fine-tuning adapts pretrained weights to a downstream task.
- Contextual embeddings depend on the surrounding sentence.
