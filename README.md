# Lightweight Speech Emotion Recognition

A compact CNN-based speech emotion classification project designed with deployment on resource-constrained devices in mind.

> The trained model artifact is reported to be under **5 MB**. The repository includes the training notebook and a pretrained Keras model.

## Overview

This project explores speech emotion recognition using a convolutional neural network (CNN). The primary engineering objective was to keep the model lightweight while retaining useful emotion-discriminative representations from speech audio.

The work is associated with a research publication:

**Research paper:** [IEEE Xplore – project publication](https://ieeexplore.ieee.org/document/11448083)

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
