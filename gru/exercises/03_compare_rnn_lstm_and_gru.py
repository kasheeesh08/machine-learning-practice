"""Compare SimpleRNN, LSTM, and GRU on the same small IMDB subset."""
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU, Dense

tf.keras.utils.set_random_seed(42)
vocab, maxlen = 8000, 150
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=vocab)
x_train, y_train = x_train[:3500], y_train[:3500]
x_test, y_test = x_test[:700], y_test[:700]
x_train = tf.keras.utils.pad_sequences(x_train, maxlen=maxlen)
x_test = tf.keras.utils.pad_sequences(x_test, maxlen=maxlen)

for layer_type in [SimpleRNN, LSTM, GRU]:
    print(f"\n--- {layer_type.__name__} ---")
    model = Sequential([
        Embedding(vocab, 32, mask_zero=True),
        layer_type(32),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_split=0.2, epochs=2, batch_size=64, verbose=0)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss={loss:.4f}, accuracy={acc:.4f}")
