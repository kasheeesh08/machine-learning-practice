"""Train a compact Transformer encoder for IMDB sentiment classification."""
import tensorflow as tf
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(42)
vocab_size, maxlen, d_model = 10000, 160, 64
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=vocab_size)
x_train, y_train = x_train[:5000], y_train[:5000]
x_test, y_test = x_test[:1000], y_test[:1000]
x_train = tf.keras.utils.pad_sequences(x_train, maxlen=maxlen)
x_test = tf.keras.utils.pad_sequences(x_test, maxlen=maxlen)

class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, d_model):
        super().__init__()
        self.token_embedding = layers.Embedding(vocab_size, d_model, mask_zero=True)
        self.position_embedding = layers.Embedding(maxlen, d_model)

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[-1], delta=1)
        return self.token_embedding(x) + self.position_embedding(positions)

inputs = layers.Input(shape=(maxlen,), dtype="int32")
x = TokenAndPositionEmbedding(maxlen, vocab_size, d_model)(inputs)
attn = layers.MultiHeadAttention(num_heads=4, key_dim=d_model // 4)(x, x)
x = layers.LayerNormalization(epsilon=1e-6)(x + attn)
ffn = layers.Dense(128, activation="relu")(x)
ffn = layers.Dense(d_model)(ffn)
x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
x = layers.GlobalAveragePooling1D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(x_train, y_train, validation_split=0.2, epochs=3, batch_size=64)
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test loss: {loss:.4f} | Test accuracy: {accuracy:.4f}")
