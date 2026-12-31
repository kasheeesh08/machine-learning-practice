# Long Short-Term Memory (LSTM)

Additional practice after the RNN topic. These are original learning exercises,
not claimed to be official CampusX source material.

## Exercises
1. Inspect the LSTM forget, input, candidate-memory, and output gates numerically.
2. Build an LSTM sentiment classifier using a subset of IMDB reviews.
3. Compare SimpleRNN and LSTM on the same sentiment task.
4. Use an LSTM to forecast the next value in a synthetic time series.

## Install
Activate the repository `.venv`, then:

```powershell
python -m pip install numpy matplotlib tensorflow
```

## Run from repository root

```powershell
python .\lstm\exercises\01_understand_lstm_gates.py
python .\lstm\exercises\02_build_lstm_sentiment_classifier.py
python .\lstm\exercises\03_compare_simple_rnn_and_lstm.py
python .\lstm\exercises\04_sequence_forecasting_with_lstm.py
```

The IMDB dataset is downloaded by Keras on first use. The forecasting exercise generates
its own synthetic series. Training time depends on hardware; the sentiment exercises
use subsets to reduce runtime.

## Key concepts
- The forget gate controls how much previous cell-state information is retained.
- The input gate controls how much candidate information is written.
- The cell state carries information through the sequence.
- The output gate controls how much cell-state information becomes the hidden state.
- LSTMs mitigate (but do not guarantee elimination of) vanishing-gradient problems.
