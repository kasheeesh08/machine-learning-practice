# Recurrent Neural Networks (RNNs)

Additional practice following Word Embeddings. These are original learning exercises,
not claimed to be official CampusX source material.

## Exercises
1. Understand recurrent hidden states with NumPy.
2. Train a SimpleRNN sentiment classifier on a subset of IMDB.
3. Compare SimpleRNN hidden-unit sizes.
4. Visualize a simplified vanishing-gradient illustration.

## Install
Activate the repository `.venv`, then:

```powershell
python -m pip install numpy matplotlib tensorflow
```

## Run from repository root

```powershell
python .\rnn\exercises\01_understand_sequences_and_hidden_state.py
python .\rnn\exercises\02_build_simple_rnn_on_imdb.py
python .\rnn\exercises\03_compare_rnn_units_and_sequence_length.py
python .\rnn\exercises\04_visualize_vanishing_gradient.py
```

The IMDB dataset is downloaded by Keras on first use. Training time depends on hardware.
The exercises use subsets to reduce runtime.

## Key concepts
- RNNs process sequences one time step at a time.
- Hidden states carry information from earlier steps.
- Backpropagation through time computes gradients across sequence steps.
- Vanishing gradients make long-range dependencies difficult to learn.
- LSTM and GRU architectures help preserve useful information over longer sequences.
