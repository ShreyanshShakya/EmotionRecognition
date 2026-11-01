# Lightweight Speech Emotion Recognition

A compact CNN-based speech emotion classification project designed with deployment on resource-constrained devices in mind.

> The trained model artifact is reported to be under **5 MB**. The repository includes the training notebook and a pretrained Keras model.

## Overview

This repository contains a lightweight, eight-class speech-emotion classifier trained on the **RAVDESS emotional speech audio** dataset. The notebook augments WAV recordings, extracts MFCC-based acoustic features, compresses them with PCA, reshapes them into image-like tensors and trains a compact 2D CNN.

## End-to-end pipeline

```mermaid
flowchart TD
  WAV["RAVDESS speech WAV files"] --> AUG["Audio augmentation\noriginal + pitch shift ±2\ntime stretch 0.8 / 1.2 + noise"]
  AUG --> MFCC["13 MFCC coefficients"]
  MFCC --> DELTA["First-order delta"]
  DELTA --> DDELTA["Second-order delta"]
  MFCC --> STACK["Concatenate feature maps\n39 coefficient channels"]
  DELTA --> STACK
  DDELTA --> STACK
  STACK --> PAD["Pad / truncate to 200 frames"]
  PAD --> FLAT["Flatten each feature map"]
  FLAT --> PCA["PCA dimensionality reduction\n121 components"]
  PCA --> IMG["Reshape 11 × 11 × 1\nresize to 32 × 32 × 1"]
  IMG --> SPLIT["Train / test split\n80 / 20"]
  SPLIT --> CNN["2D CNN classifier"]
  CNN --> EVAL["Classification report\nconfusion matrix"]
  CNN --> SAVE["Save Keras model (.h5)"]
```

## Audio feature extraction

For each input WAV recording, the notebook generates up to six versions:
- Original audio.
- Pitch shifted by +2 and -2 semitones.
- Time stretched at rates 1.2 and 0.8.
- Additive Gaussian noise.

Each version is converted into a feature representation using **13 MFCCs**, their first-order temporal deltas and second-order deltas. These 39 feature channels are padded or truncated to 200 time frames, flattened, reduced to 121 PCA components, reshaped to 11 × 11 and resized to a 32 × 32 single-channel input tensor.

## CNN architecture

```mermaid
flowchart TB
  IN["Input feature tensor\n32 × 32 × 1"] --> C1["Conv2D · 32 filters\n3 × 3 · ReLU · L2"]
  C1 --> BN1["Batch Normalization"]
  BN1 --> P1["MaxPool 2 × 2"]
  P1 --> D1["Dropout 0.4"]
  D1 --> C2["Conv2D · 64 filters\n3 × 3 · ReLU · L2"]
  C2 --> BN2["Batch Normalization"]
  BN2 --> P2["MaxPool 2 × 2"]
  P2 --> D2["Dropout 0.4"]
  D2 --> FLAT["Flatten"]
  FLAT --> FC["Dense · 128 · ReLU · L2"]
  FC --> D3["Dropout 0.4"]
  D3 --> OUT["Dense · 8 · Softmax"]
```

The CNN uses two convolutional blocks followed by a 128-unit dense layer and an eight-class softmax output. Training uses Adam (learning rate 0.0001), categorical cross-entropy, class weights, early stopping and learning-rate reduction on validation-loss plateaus.

## Emotion classes

The notebook uses the RAVDESS filename emotion identifier and maps IDs 1–8 to zero-based model labels:

| RAVDESS ID | Emotion |
|---:|---|
| 1 | Neutral |
| 2 | Calm |
| 3 | Happy |
| 4 | Sad |
| 5 | Angry |
| 6 | Fearful |
| 7 | Disgust |
| 8 | Surprised |

## Evaluation and reproducibility

The notebook reports a classification report, confusion matrix, training/validation accuracy and loss curves. It also saves the fitted PCA transformer as `pca_model.pkl` and the trained Keras classifier as `emotion_detection_model.h5`.

**Important reproducibility note:** augmentation is performed before the random train/test split, so augmented versions of one source recording can land in both partitions. PCA is also fitted before the split, and the held-out test partition is used as `validation_data` during training. These choices can make the reported evaluation optimistic. A stronger evaluation should split by original recording (or actor) first, augment only the training partition, fit PCA on training data only and reserve a separate validation set plus untouched test set.

The serialized CNN alone is not the complete inference pipeline: reproduce the MFCC construction, fixed-length padding, PCA transformation and resize operation in the same order. Keep the fitted `pca_model.pkl` alongside the Keras model for compatible predictions.


## Repository contents

| File | Description |
|---|---|
| `EmotionRecognition.ipynb` | Notebook containing the model development and experimentation workflow |
| `emotion_detection_model.h5` | Pretrained Keras model artifact |
| `LICENSE` | CC0 1.0 Universal |

## Model and implementation

- **Task:** Speech emotion classification
- **Model family:** Convolutional Neural Network (CNN)
- **Framework:** TensorFlow / Keras
- **Artifact format:** HDF5 (`.h5`)
- **Reported model size:** Less than 5 MB

The model was trained using Kaggle GPU resources. The notebook is the source of truth for the precise preprocessing, architecture, and training configuration.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/ShreyanshShakya/EmotionRecognition.git
cd EmotionRecognition
```

### 2. Install the runtime dependencies

Create a virtual environment and install Jupyter, TensorFlow, and the audio/data-processing packages required by the notebook. Check the notebook imports for the exact versions compatible with your environment.

### 3. Explore the notebook

Open `EmotionRecognition.ipynb` and follow its cells in order to inspect preprocessing, model development, and evaluation.

### 4. Load the pretrained model

```python
from tensorflow.keras.models import load_model

model = load_model("emotion_detection_model.h5")
model.summary()
```

The expected input shape and audio preprocessing must match the pipeline used during training. Refer to the notebook before preparing inference inputs.

## Reproducibility notes

- Training was performed in a Kaggle GPU environment.
- The original README recommends a GPU with at least 14 GB memory for retraining; inference requirements are different and depend on the input pipeline.
- Validate the model against your target audio dataset before using it in a new application.

## License

This project is released under the **Creative Commons Zero v1.0 Universal (CC0 1.0)** license. See [LICENSE](LICENSE).

## Author

**Shreyansh Shakya**

- GitHub: [@ShreyanshShakya](https://github.com/ShreyanshShakya)
- Portfolio: [shreyanshshakya.github.io](https://shreyanshshakya.github.io)
