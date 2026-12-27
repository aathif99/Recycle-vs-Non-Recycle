# Recycle vs Non-Recycle Waste Image Classification

A deep learning project that classifies RGB waste images into **Recyclable (`1`)** and **Non-Recyclable (`0`)** categories using Convolutional Neural Networks (CNNs) built with TensorFlow/Keras.

Developed for **ICT3212 – Artificial Intelligence**, Department of Computing, Faculty of Applied Sciences, Rajarata University of Sri Lanka (**Team NueroNet**).

## Repository Contents

| File | Description |
| --- | --- |
| `implementation_1.ipynb` | Baseline CNN model notebook (3 convolutional blocks, 20 epochs) |
| `implementation_2.ipynb` | Improved CNN model notebook (4 convolutional blocks, L2 regularization, Dropout, EarlyStopping, custom Adam LR) |
| `model_1.h5` | Saved Keras model from Implementation 1 (Baseline CNN) |
| `model_2.h5` | Saved Keras model from Implementation 2 (Improved CNN) |
| `implentation_01.docx` | Summary report for Implementation 1 |
| `implentation_02.docx` | Summary report for Implementation 2 (comparison, overfitting analysis, final results) |

## Dataset

The dataset consists of balanced RGB waste images resized to `224 x 224` during preprocessing and split into training, validation, and test sets:

| Split | Non-Recyclable (`0`) | Recyclable (`1`) | Total |
| --- | ---: | ---: | ---: |
| Training (`TRAIN`) | 7,700 | 7,700 | 15,400 |
| Validation (`VALID`) | 1,650 | 1,650 | 3,300 |
| Test (`TEST`) | 1,650 | 1,650 | 3,300 |
| **Total** | **11,000** | **11,000** | **22,000** |

> **Note:** The raw dataset (`dataset.zip`) is not included in this repository. Both notebooks expect the extracted archive at `/content/dataset/` with `TRAIN/`, `VALID/`, and `TEST/` subdirectories in Google Colab.

## Model Architectures

### Implementation 1 – Baseline CNN (`model_1.h5`)
- `Conv2D(4, 3x3, relu)` → `MaxPooling2D(2x2)`
- `Conv2D(8, 3x3, relu)` → `MaxPooling2D(2x2)`
- `Conv2D(16, 3x3, relu)` → `MaxPooling2D(2x2)`
- `Flatten` → `Dense(18, relu)` → `Dense(1, sigmoid)`
- Trained for **20 epochs**

### Implementation 2 – Improved CNN (`model_2.h5`)
- `Conv2D(32, 3x3, relu, L2=0.001)` → `MaxPooling2D(2x2)`
- `Conv2D(64, 3x3, relu, L2=0.001)` → `MaxPooling2D(2x2)`
- `Conv2D(128, 3x3, relu, L2=0.001)` → `MaxPooling2D(2x2)`
- `Conv2D(128, 3x3, relu, L2=0.001)` → `MaxPooling2D(2x2)`
- `Flatten` → `Dense(128, relu, L2=0.001)` → `Dropout(0.5)` → `Dense(1, sigmoid)`
- Optimizer: `Adam(learning_rate=0.0005)` with `binary_crossentropy` loss
- Trained for up to **30 epochs** with `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`

## Results Comparison (Test Set – 3,300 Images)

| Metric | Implementation 1 (Baseline) | Implementation 2 (Improved) |
| --- | ---: | ---: |
| **Test Accuracy** | 80.97% | **88.48%** |
| **Test Loss** | 0.8229 | **0.3284** |
| **Precision (Recyclable)** | 0.8931 | **0.9009** |
| **Recall (Recyclable)** | 0.7036 | **0.8648** |
| **F1 Score (Recyclable)** | 0.7871 | **0.8825** |

### Per-Class Classification Report

**Implementation 1:**
| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Non-Recyclable | 0.76 | 0.92 | 0.83 | 1,650 |
| Recyclable | 0.89 | 0.70 | 0.79 | 1,650 |

**Implementation 2:**
| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Non-Recyclable | 0.87 | 0.90 | 0.89 | 1,650 |
| Recyclable | 0.90 | 0.86 | 0.88 | 1,650 |

## How to Run

### Using the Notebooks (Google Colab)
1. Upload `implementation_1.ipynb` or `implementation_2.ipynb` to Google Colab.
2. Upload your `dataset.zip` containing `TRAIN/`, `VALID/`, and `TEST/` folders (each with `Non-Recyclable` and `Recyclable` subfolders).
3. Run the cells sequentially to train, evaluate, and generate plots/confusion matrices.

### Using a Saved Model for Inference
```python
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("model_2.h5")

img = image.load_img("sample.jpg", target_size=(224, 224))
x = image.img_to_array(img) / 255.0
x = np.expand_dims(x, axis=0)

prob = model.predict(x)[0][0]
label = "Recyclable" if prob >= 0.5 else "Non-Recyclable"
print(f"Prediction: {label} ({prob:.4f})")
```

## Team – NueroNet

| Name | Registration Number | Index No |
| --- | --- | --- |
| M. N. F Laiza | ICT/2022/117 | 5719 |
| M. A. F Nuha | ICT/2022/106 | 5709 |
| M. F. R Azara | ICT/2022/009 | 5617 |
| M. T. M Aathif | ICT/2022/129 | 5730 |
| G. C. P. A Hemasiri | ICT/2022/067 | 5671 |
