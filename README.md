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

## Dataset

The dataset consists of balanced RGB waste images resized to `224 x 224` during preprocessing and split into training, validation, and test sets:

| Split | Non-Recyclable (`0`) | Recyclable (`1`) | Total |
| --- | ---: | ---: | ---: |
| Training (`TRAIN`) | 7,700 | 7,700 | 15,400 |
| Validation (`VALID`) | 1,650 | 1,650 | 3,300 |
| Test (`TEST`) | 1,650 | 1,650 | 3,300 |
| **Total** | **11,000** | **11,000** | **22,000** |

> **Note:** The raw dataset (`dataset.zip`) is not included in this repository. Both notebooks expect the extracted archive at `/content/dataset/` with `TRAIN/`, `VALID/`, and `TEST/` subdirectories in Google Colab.
