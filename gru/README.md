# Gated Recurrent Unit (GRU)

Additional practice after LSTM. These are original learning exercises, not official
CampusX source exercises.

## Exercises
1. Understand the GRU update and reset gates numerically.
2. Build a GRU sentiment classifier on a subset of IMDB.
3. Compare SimpleRNN, LSTM, and GRU on the same task.
4. Forecast a synthetic time series using a GRU.

## Install
Activate the repository `.venv`, then:

```powershell
python -m pip install numpy matplotlib tensorflow
```

## Run from repository root

```powershell
python .\gru\exercises\01_understand_gru_gates.py
python .\gru\exercises\02_build_gru_sentiment_classifier.py
python .\gru\exercises\03_compare_rnn_lstm_and_gru.py
python .\gru\exercises\04_gru_sequence_forecasting.py
```

IMDB downloads on first use in exercises 2 and 3. Exercise 4 generates synthetic data.
Training time depends on hardware; sentiment exercises use subsets.

## Key concepts
- GRU uses update and reset gates.
- It combines memory and hidden-state representation rather than maintaining a
  separate LSTM-style cell state.
- GRUs often have fewer parameters than comparable LSTMs, but which performs
  better depends on data and model configuration.
