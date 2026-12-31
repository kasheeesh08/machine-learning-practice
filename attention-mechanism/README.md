# Attention Mechanism

Additional practice after RNN, LSTM, and GRU. Original learning exercises, not official
CampusX source exercises.

## Exercises
1. Implement scaled dot-product attention.
2. Visualize attention weights over tokens.
3. Build a toy single-head self-attention layer.
4. Compare dot-product and additive attention scores.

## Install
Activate the repository `.venv`:

```powershell
python -m pip install numpy matplotlib
```

## Run from repository root

```powershell
python .\attention-mechanism\exercises\01_scaled_dot_product_attention.py
python .\attention-mechanism\exercises\02_visualize_attention_weights.py
python .\attention-mechanism\exercises\03_build_toy_self_attention.py
python .\attention-mechanism\exercises\04_compare_attention_score_methods.py
```

No external dataset or model download is required.

## Key concepts
- Query (Q): what a token is looking for.
- Key (K): what a token offers for matching.
- Value (V): information combined using attention weights.
- Softmax converts scores into weights.
- Scaled dot-product attention computes softmax(QK-transpose / sqrt(d_k)) V.
- Self-attention lets tokens attend to other tokens in the same sequence.
- Multi-head attention uses multiple learned attention projections in parallel.
