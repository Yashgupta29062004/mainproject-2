# 🫁 Pneumonia Detection — CNN X-Ray Classifier

A deep learning model that classifies chest X-ray images as **Pneumonia** or **Normal** using a Convolutional Neural Network trained on the Kaggle Chest X-Ray dataset.

## Model Architecture

```
Input (224×224 Grayscale)
    → Conv2D(32) + MaxPool + BatchNorm
    → Conv2D(32) + MaxPool + BatchNorm
    → Conv2D(64) + MaxPool + BatchNorm
    → Conv2D(64) + MaxPool + BatchNorm
    → Conv2D(128) + MaxPool + BatchNorm
    → Conv2D(256) + MaxPool + BatchNorm
    → Conv2D(512) + MaxPool + BatchNorm
    → Flatten
    → Dense(512) + Dropout(0.5)
    → Dense(256) + Dropout(0.5)
    → Dense(128) + Dropout(0.5)
    → Dense(64)  + Dropout(0.5) + BatchNorm
    → Dense(1, sigmoid) → P(Normal)
```

## Dataset

**[Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)**

| Split | PNEUMONIA | NORMAL |
|-------|-----------|--------|
| Train | ~3875 | ~1341 |
| Test  | 390 | 234 |
| Val   | 8 | 8 |

Class imbalance handled via data augmentation (rotation, shift, zoom, flip).

## Training

```bash
# Install dependencies
pip install tensorflow numpy scikit-learn opencv-python matplotlib seaborn

# Download dataset from Kaggle
kaggle datasets download paultimothymooney/chest-xray-pneumonia

# Run training notebook
python pneumonia_training.py
```

## Model File

⚠️ The trained model (`pneumonia_model.pkl`, 23MB) is **not committed** to this repository due to size constraints.

**To get the model:**
- **Option A:** Download from [Releases](../../releases) page
- **Option B:** Train locally using `pneumonia_training.py` (requires ~2GB VRAM or use Google Colab)

Place the model file in the **project root** as `model12 (1).pkl`.

## Usage via Hub API

```bash
curl -X POST http://localhost:8000/pneumonia/predict \
  -F "file=@chest_xray.jpg"
# Returns: {"result": "Normal — No Pneumonia", "is_positive": false, "confidence": "87.3"}
```

## Key Training Techniques

- **Data Augmentation** — rotation, width/height shift, zoom, horizontal flip
- **Class Imbalance Handling** — augmented normal class to match pneumonia count
- **EarlyStopping** — monitors `val_loss`, patience=6
- **ReduceLROnPlateau** — reduces LR by 0.3x when `val_accuracy` plateaus
- **L2 Regularization** — on all Dense layers
