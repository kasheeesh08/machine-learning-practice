"""Build and run a small Transformer encoder block with Keras."""
import tensorflow as tf
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(42)
batch_size, sequence_length, d_model = 2, 12, 32
num_heads, ff_dim = 4, 64

inputs = tf.random.normal((batch_size, sequence_length, d_model))
attention = layers.MultiHeadAttention(
    num_heads=num_heads, key_dim=d_model // num_heads, dropout=0.1
)(inputs, inputs)
x = layers.LayerNormalization(epsilon=1e-6)(inputs + attention)

ffn = tf.keras.Sequential([
    layers.Dense(ff_dim, activation="relu"),
    layers.Dense(d_model),
])
ffn_output = ffn(x)
outputs = layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)

print("Input shape:", inputs.shape)
print("Encoder output shape:", outputs.shape)
print("Encoder block: self-attention + residual/norm + feed-forward + residual/norm")
