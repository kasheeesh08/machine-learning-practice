# Transformers

Additional ML practice following the Attention Mechanism topic. These are original
learning exercises, not claimed to be official CampusX source exercises.

## Exercises
1. Implement and visualize sinusoidal positional encodings.
2. Build a Transformer encoder block using Keras MultiHeadAttention.
3. Train a compact Transformer encoder for IMDB sentiment classification.
4. Inspect attention-score matrices from multi-head self-attention.

## Install
Activate the repository `.venv`, then:

```powershell
python -m pip install numpy matplotlib tensorflow
```

## Run from repository root

```powershell
python .\transformers\exercises\01_positional_encoding_from_scratch.py
python .\transformers\exercises\02_build_transformer_encoder_block.py
python .\transformers\exercises\03_transformer_imdb_classifier.py
python .\transformers\exercises\04_inspect_multihead_attention.py
```

The IMDB dataset downloads on first use in exercise 3. Training time depends on hardware;
the exercise uses a subset to keep the workload smaller.

## Key concepts
- Self-attention allows each token to attend to other tokens in the sequence.
- Positional information is added because attention alone does not encode token order.
- Multi-head attention learns several attention patterns in parallel.
- A Transformer encoder block uses attention, residual connections, layer normalization,
  and a position-wise feed-forward network.
- This starter implements an encoder-only classifier, not a GPT-style decoder.
