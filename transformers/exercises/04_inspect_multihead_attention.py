"""Inspect the attention-score tensor returned by Keras MultiHeadAttention."""
import tensorflow as tf
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(7)
tokens = ["the", "model", "learns", "patterns"]
x = tf.random.normal((1, len(tokens), 32))
mha = layers.MultiHeadAttention(num_heads=4, key_dim=8)
output, scores = mha(x, x, return_attention_scores=True)

print("Tokens:", tokens)
print("Output shape:", output.shape)
print("Attention score shape:", scores.shape)
print("Attention matrix for head 1:")
print(tf.round(scores[0, 0] * 100) / 100)
print("Each query position has a distribution over key positions.")
