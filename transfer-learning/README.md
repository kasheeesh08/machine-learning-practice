# Transfer Learning with MobileNetV2

These four exercises demonstrate inference with ImageNet weights, frozen-feature extraction, fine-tuning, and a small scratch-vs-transfer comparison using CIFAR-10. This is additional practice beyond the original CampusX ZIP.

## Setup (Windows PowerShell)
Run from the repository root after activating `.venv`:

```powershell
python -m pip install --upgrade pip
python -m pip install tensorflow matplotlib numpy
```

TensorFlow downloads CIFAR-10 automatically on first use. MobileNetV2 downloads pretrained ImageNet weights on first use. An internet connection is required for these first downloads.

## Run exercises

```powershell
python .\transfer-learning\exercises\01_pretrained_mobilenet_inference.py
python .\transfer-learning\exercises\02_feature_extraction_frozen_base.py
python .\transfer-learning\exercises\03_fine_tune_mobilenet.py
python .\transfer-learning\exercises\04_compare_scratch_and_transfer.py
```

The training exercises intentionally use small CIFAR-10 subsets and a few epochs to keep runtime manageable. Results will vary by hardware, TensorFlow version, and random initialization.

## Key concepts
- **Pretrained model:** a network whose weights were learned on a large source dataset (here, ImageNet).
- **Feature extraction:** freeze the pretrained base and train a new task-specific head.
- **Fine-tuning:** unfreeze selected later layers and continue training with a very small learning rate.
- **Preprocessing:** MobileNetV2 expects its `preprocess_input` transformation; use it consistently.
- **Data leakage:** keep the test set out of training and model-selection decisions.

## Important distinction
CIFAR-10 classes do not exactly match ImageNet's 1,000 classes. Exercise 1 displays ImageNet labels as a demonstration of pretrained inference; the later exercises replace the original classifier with a 10-class CIFAR-10 head.
