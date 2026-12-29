# Deep Learning with TensorFlow / Keras

## Overview
Practice building, training, evaluating, saving, and using neural networks with TensorFlow's Keras API.

## Exercises
1. `01_keras_sequential_classifier.py` — build a feed-forward binary classifier with Dense layers.
2. `02_training_callbacks_and_history.py` — inspect learning curves and use EarlyStopping and ModelCheckpoint.
3. `03_cnn_mnist.py` — build a convolutional neural network for handwritten-digit classification.
4. `04_save_load_and_predict.py` — save a model in `.keras` format, reload it, and predict.

## Setup
Activate your existing virtual environment, then install dependencies:

```powershell
python -m pip install tensorflow scikit-learn matplotlib numpy
```

TensorFlow installation support depends on your Python version and operating system. If installation fails, check the current TensorFlow installation guide and use a supported Python version/environment rather than randomly downgrading packages.

## Run
From the repository root:

```powershell
python .\deep-learning-tensorflow\exercises\01_keras_sequential_classifier.py
python .\deep-learning-tensorflow\exercises\02_training_callbacks_and_history.py
python .\deep-learning-tensorflow\exercises\03_cnn_mnist.py
python .\deep-learning-tensorflow\exercises\04_save_load_and_predict.py
```

The first MNIST run downloads the dataset through Keras. The scripts also create model files in the current working directory; do not commit generated model files unless intentionally needed.

## Key concepts
- `Sequential`: stack layers in order.
- `Dense`: fully connected neural-network layer.
- `compile`: configure optimizer, loss, and metrics.
- `fit`: train the model.
- `evaluate`: measure performance on held-out data.
- `EarlyStopping`: stop when validation performance stops improving.
- `Dropout`: regularization technique that randomly disables units during training.
- `Conv2D` and `MaxPooling2D`: common CNN layers for image data.
- `.keras`: recommended Keras model-saving format.

## Important practices
- Fit preprocessing such as `StandardScaler` on training data only, then transform validation/test data.
- Keep the test set separate from model tuning.
- Monitor validation metrics for overfitting.
- Neural-network results can vary slightly due to random initialization and hardware.
