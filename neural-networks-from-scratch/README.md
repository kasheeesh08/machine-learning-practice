# Neural Networks from Scratch

## Overview
Implement foundational neural-network concepts with NumPy before using deep-learning frameworks.

## Exercises
1. `01_perceptron_from_scratch.py` — binary perceptron and its weight updates.
2. `02_activation_functions.py` — sigmoid, tanh, ReLU and Leaky ReLU.
3. `03_forward_propagation_and_loss.py` — a two-layer forward pass and binary cross-entropy.
4. `04_backpropagation_binary_classifier.py` — gradient calculation and training with gradient descent.

## Install
```bash
python -m pip install numpy matplotlib
```

## Run
Run each script from the repository root using the commands in the accompanying instructions.

## Key ideas
- A neuron computes a weighted sum plus a bias, then applies an activation function.
- Forward propagation computes predictions layer by layer.
- A loss function measures prediction error.
- Backpropagation applies the chain rule to calculate gradients.
- Gradient descent updates weights and biases to reduce the loss.

These examples use small synthetic datasets and educational NumPy implementations; they are not intended as production training code.
