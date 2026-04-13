# 🗑️ Garbage Classification using Deep Learning

A deep learning project that classifies garbage images into 10 categories using 5 different CNN architectures, combining two public datasets for robust training.

---

## 📁 Dataset

Two datasets were merged for this project:

| Dataset | Source | Classes |
|---|---|---|
| **TrashNet** | Kaggle (feyzazkefe/trashnet) | cardboard, glass, metal, paper, plastic, trash |
| **Garbage Classification V2** | Kaggle (sumn2u/garbage-classification-v2) | metal, glass, biological, paper, battery, trash, cardboard, shoes, clothes, plastic |

**Final merged dataset — 10 classes:**
`battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`

**Split:** 70% Train / 15% Validation / 15% Test (stratified)

---

## 🧠 Models

Five models were trained and compared:

| Model | Type | Parameters | Notes |
|---|---|---|---|
| **SimpleCNN** | Custom from scratch | ~2M | Baseline model, 4 conv blocks |
| **VGG16** | Transfer Learning | ~138M | Oxford VGG Group, 2014 |
| **ResNet50** | Transfer Learning | ~25M | Microsoft, skip connections, 2015 |
| **MobileNetV2** | Transfer Learning | ~3.4M | Google, lightweight, mobile-friendly |
| **InceptionV3** | Transfer Learning | ~23M | Google, multi-scale inception modules |

All transfer learning models use a **2-phase training approach:**
- **Phase 1** — Freeze pretrained base, train only the custom dense head
- **Phase 2** — Unfreeze last layers of base and fine-tune at a very low learning rate

---

## 🏗️ Project Structure

```
├── GarbageClassifier2.ipynb   # Main notebook (run on Kaggle)
├── outputs/
│   ├── SimpleCNN_final.keras
│   ├── VGG16_final.keras
│   ├── ResNet50_final.keras
│   ├── MobileNetV2_final.keras
│   ├── InceptionV3_final.keras
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── sample_predictions.png
│   ├── *_confusion_matrix.png
│   └── *_training_curves.png
└── README.md
```

---

## ⚙️ Training Configuration

```
Image Size   : 224 × 224
Batch Size   : 32
Max Epochs   : 30 (with early stopping)
Optimizer    : Adam
Loss         : Categorical Crossentropy
```

**Data Augmentation (training only):**
- Random rotation (±20°)
- Width/height shift
- Zoom (±15%)
- Horizontal flip
- Brightness adjustment

**Callbacks:**
- `EarlyStopping` — stops training if val_loss doesn't improve for 5 epochs
- `ReduceLROnPlateau` — reduces learning rate by 0.3x if val_loss plateaus for 3 epochs
- `ModelCheckpoint` — saves best weights automatically

---

## 📊 Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| InceptionV3 | - | - |
| ResNet50 | - | - |
| MobileNetV2 | - | - |
| VGG16 | - | - |
| SimpleCNN | - | - |

> Results will be updated after full training run.

---

## 🖼️ Sample Predictions

The notebook generates a 3×4 grid of sample predictions showing:
- ✅ **Green border** — correct prediction
- ❌ **Red border** — wrong prediction
- True label, predicted label, and confidence %

---

## 🚀 How to Run

1. Open [Kaggle](https://www.kaggle.com) and create a new notebook
2. Add these datasets:
   - `feyzazkefe/trashnet`
   - `sumn2u/garbage-classification-v2`
3. Enable **GPU accelerator** (Settings → Accelerator → GPU T4)
4. Upload `GarbageClassifier2.ipynb`
5. Run all cells from top to bottom

---

## 📦 Requirements

All dependencies are pre-installed in Kaggle's environment:
```
tensorflow >= 2.19
numpy
pandas
matplotlib
seaborn
scikit-learn
Pillow
```

---

## 🔍 Key Concepts

**Transfer Learning** — Using a model pretrained on ImageNet and fine-tuning it on a new task. Works well because low-level visual features (edges, textures, shapes) are universal across image classification tasks.

**Data Augmentation** — Artificially expanding the training set by applying random transformations to images. Reduces overfitting and improves generalization.

**Early Stopping** — Automatically stops training when the model stops improving on validation data, saving time and preventing overfitting.

**Macro F1 Score** — Evaluation metric that averages F1 score across all classes equally. More reliable than accuracy when classes are imbalanced.

---

## 👤 Author

Made By Rahul using TensorFlow & Kaggle GPU
