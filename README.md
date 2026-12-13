# Lightweight Speech Emotion Recognition

A compact, eight-class speech emotion recognition (SER) model built with a 2D CNN, MFCC-derived features, and data augmentation. The project accompanies a paper published at **IEEE DECoN 2025**.

## Publication

**Speech Emotion Recognition: A Human-Centric Framework with Enhanced Data Augmentation and Lightweight CNN**

- Venue: 2025 International Conference on Data, Energy and Communication Networks (DECoN)
- DOI: [10.1109/DECoN67170.2025.11448083](https://doi.org/10.1109/DECoN67170.2025.11448083)
- Dataset identified in the paper abstract: **RAVDESS**
- Accuracy reported in the paper abstract: **72%**

The paper's reported result should be cited as a publication result, not as evidence of speaker-independent or cross-corpus generalization.

## Project scope

The repository notebook uses the **Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)**. It does not show a CREMA-D training or evaluation pipeline. CREMA-D is therefore not claimed as a dataset used by this repository or the cited paper.

The notebook workflow is:

1. Load RAVDESS WAV recordings.
2. Generate augmented versions: original audio, pitch shifts of +2 and -2 semitones, time stretching at rates 1.2 and 0.8, and additive Gaussian noise.
3. Extract 13 MFCCs, first-order deltas, and second-order deltas (39 feature channels).
4. Pad or truncate each feature map to 200 frames.
5. Flatten the features and reduce them to 121 components using PCA.
6. Reshape to 11 × 11, resize to 32 × 32, and pass the result to a 2D CNN.
7. Predict one of eight RAVDESS emotion labels.

## CNN architecture

The notebook defines a compact Keras Sequential CNN:

- Input: 32 × 32 × 1
- Convolutional block 1: 32 filters, 3 × 3, ReLU, batch normalization, max pooling, dropout
- Convolutional block 2: 64 filters, 3 × 3, ReLU, batch normalization, max pooling, dropout
- Dense layer: 128 units with ReLU and dropout
- Output: 8-unit softmax

Training configuration in the notebook includes Adam (learning rate 0.0001), categorical cross-entropy, class weighting, early stopping, and learning-rate reduction on validation-loss plateaus.

## Emotion classes

The notebook maps the RAVDESS filename emotion identifiers to these eight classes:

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

## Model artifact

The repository includes `emotion_detection_model.h5` (3,841,176 bytes, approximately 3.66 MiB), which is below 5 MB.

**Important:** the HDF5 file contains the CNN, not the complete feature-processing pipeline. The notebook fits and saves a PCA transformer as `pca_model.pkl`, but that PCA file is not currently included in this repository. Reproducing predictions from raw audio therefore requires the matching PCA transformer and the exact MFCC, padding, PCA, and resize steps used during training.

## Evaluation: important limitations

The notebook's evaluation procedure is not a clean independent test:

- Audio augmentation is performed before the random train/test split. Augmented variants of the same original recording can therefore appear in both partitions.
- PCA is fitted on the complete feature set before the split, allowing information from the eventual test partition to influence the transformation.
- The held-out test partition is passed to Keras as `validation_data` during training and is then used for reported evaluation.

These choices can make the notebook's reported holdout performance optimistic. The paper abstract reports 72% accuracy on RAVDESS; this number should be attributed to the paper. A rigorous new estimate would require splitting original recordings (ideally by actor) before augmentation, fitting PCA on training data only, using a separate validation set, and evaluating once on an untouched test set.

No speaker-independent, cross-corpus, or CREMA-D performance claim is made here. No inference-latency claim is made because a reproducible latency benchmark is not included in this repository.

## Repository contents

| File | Description |
|---|---|
| `EmotionRecognition.ipynb` | Notebook with preprocessing, augmentation, PCA, model training, and evaluation |
| `emotion_detection_model.h5` | Trained Keras CNN artifact |
| `LICENSE` | CC0 1.0 Universal |

## Getting started

```bash
git clone https://github.com/ShreyanshShakya/EmotionRecognition.git
cd EmotionRecognition
```

Open `EmotionRecognition.ipynb` in Jupyter or Kaggle and follow the cells in order. The notebook expects the RAVDESS audio dataset; update the dataset path in the notebook for your environment.

To inspect the saved CNN:

```python
from tensorflow.keras.models import load_model

model = load_model("emotion_detection_model.h5")
model.summary()
```

Loading the CNN alone does not provide raw-audio inference; the matching preprocessing and PCA transformer are also required.

## License

This project is released under the **Creative Commons Zero v1.0 Universal (CC0 1.0)** license. See [LICENSE](LICENSE).

## Author

**Shreyansh Shakya**

- GitHub: [@ShreyanshShakya](https://github.com/ShreyanshShakya)
- Portfolio: [shreyanshshakya.github.io](https://shreyanshshakya.github.io)
