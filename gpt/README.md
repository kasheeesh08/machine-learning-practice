# GPT and Generative Pretrained Transformers

This is an **additional practice topic** created after the topics available in the CampusX source archive. It is not presented as an official CampusX day.

## Exercises

1. `01_tokenization_and_causal_mask.py` — inspect GPT-2 tokens and see how causal masking prevents looking ahead.
2. `02_gpt2_pretrained_text_generation.py` — generate text using pretrained GPT-2.
3. `03_compare_greedy_temperature_and_topk.py` — compare three decoding strategies.
4. `04_build_tiny_gpt_from_scratch.py` — train a tiny character-level decoder-only language model.

## Setup

From the repository root, activate your existing virtual environment and install:

```powershell
python -m pip install torch transformers numpy
```

The pretrained GPT-2 exercises download model/tokenizer files from Hugging Face on first run. Internet access and disk space are required. Generation may be slow on CPU.

## Run

```powershell
python .\gpt\exercises\01_tokenization_and_causal_mask.py
python .\gpt\exercises\02_gpt2_pretrained_text_generation.py
python .\gpt\exercises\03_compare_greedy_temperature_and_topk.py
python .\gpt\exercises\04_build_tiny_gpt_from_scratch.py
```

## Key ideas

- GPT is based on a **decoder-only Transformer**.
- Causal masking blocks each position from attending to future tokens.
- Autoregressive generation predicts one next token at a time, then feeds it back as context.
- Greedy decoding chooses the highest-probability next token.
- Temperature changes the sharpness/randomness of the sampling distribution.
- Top-k sampling restricts the candidate set to the k most likely tokens.

## BERT vs GPT

- BERT is an encoder model trained to build bidirectional contextual representations; it is commonly used for language understanding.
- GPT is a causal decoder model trained for next-token prediction; it is commonly used for text generation.
