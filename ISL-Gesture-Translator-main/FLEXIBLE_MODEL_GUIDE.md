# 🎯 Flexible Model Guide - 1 or 2 Hands Detection

## 🌟 Overview

This flexible model can handle **both 1 hand and 2 hands** in the same model using a smart padding strategy.

### How It Works

**Feature Dimension: 126 (always)**
- 1 hand detected: 63 features + 63 zeros = 126 features
- 2 hands detected: 63 + 63 features = 126 features

The model learns that zeros mean "no second hand" and real values mean "second hand present".

---

## 🚀 Complete Workflow

### Step 1: Extract Features (Flexible)

```bash
python extract_features_flexible.py
```

**What it does:**
- Processes all images in `dataset/` folder
- Detects 1 or 2 hands per image
- Extracts 63 features per hand
- Pads with zeros if only 1 hand detected
- Always outputs 126 features per sample
- Creates: `X_data_flexible.npy`, `y_labels_flexible.npy`

**Output example:**
```
Processing gesture: hello
  ✓ Extracted 157 samples
Processing gesture: yes
  ✓ Extracted 24 samples
...
Total samples extracted: 3077
Feature dimension: 126 (63 per hand × 2)
```

---

### Step 2: Train Model (Flexible)

```bash
python train_model_flexible.py
```

**What it does:**
- Loads flexible dataset (126 features)
- Trains SVM classifier
- Shows accuracy and classification report
- Generates confusion matrix plot
- **IMPORTANT:** Close the plot window to continue
- Creates: `gesture_model_flexible.pkl`, `scaler_flexible.pkl`

**Output example:**
```
MODEL ACCURACY: 0.9984 (99.84%)

Files saved:
  • gesture_model_flexible.pkl
  • scaler_flexible.pkl

Model Performance:
  • Accuracy: 99.84%
  • Supports: 1 or 2 hands
  • Feature dimension: 126 (63 per hand)
```

---

### Step 3: Run Flexible App

```bash
streamlit run app_flexible.py
```

**What it does:**
- Opens webcam
- Detects 1 or 2 hands automatically
- Pads features if only 1 hand detected
- Predicts gesture using flexible model
- Displays prediction with confidence
- Shows number of hands detected
- Builds sentences from gestures
- Text-to-speech support

---

## 📊 Feature Extraction Details

### Single Hand Example

```
Image: dataset/hello/0.jpg
Hands detected: 1

Features extracted:
  Hand 1: [x1, y1, z1, x2, y2, z2, ..., x21, y21, z21]  (63 features)
  Hand 2: [0, 0, 0, 0, 0, 0, ..., 0, 0, 0]              (63 zeros)
  
Total: 126 features
```

### Two Hands Example

```
Image: dataset/clapping/0.jpg
Hands detected: 2

Features extracted:
  Hand 1: [x1, y1, z1, x2, y2, z2, ..., x21, y21, z21]  (63 features)
  Hand 2: [x1, y1, z1, x2, y2, z2, ..., x21, y21, z21]  (63 features)
  
Total: 126 features
```

---

## 🎮 Using the Flexible App

### Features

1. **Automatic Hand Detection**
   - Detects 1 or 2 hands automatically
   - No need to specify beforehand

2. **Real-time Display**
   - Shows number of hands detected
   - Displays prediction confidence
   - Visual hand landmarks overlay

3. **Sentence Builder**
   - Accumulates gestures into sentences
   - Clear button to reset
   - Speak button for text-to-speech

4. **Stability Features**
   - Prediction buffer (10 frames)
   - Confidence threshold (85%)
   - Time delay between gestures (2 seconds)

### Controls

- **Clear Sentence**: Reset the sentence builder
- **Speak Sentence**: Read out the accumulated sentence
- **ESC**: Quit application (in terminal mode)

---

## 🔄 Comparison: Old vs Flexible

| Feature | Old System | Flexible System |
|---------|-----------|-----------------|
| **Hands Supported** | 1 only | 1 or 2 |
| **Feature Dimension** | 63 | 126 |
| **Model Files** | gesture_model.pkl | gesture_model_flexible.pkl |
| **Apps** | app.py, app_two_hands.py | app_flexible.py |
| **Training** | Separate for each | Single unified model |
| **Complexity** | Simple | Moderate |

---

## 💡 Advantages of Flexible Model

### 1. **Single Model for All**
- No need to maintain separate models
- One training pipeline
- Easier to update

### 2. **Automatic Adaptation**
- Handles 1 or 2 hands automatically
- No user configuration needed
- Seamless switching

### 3. **Better for Mixed Gestures**
- Some gestures use 1 hand (hello, yes)
- Some gestures use 2 hands (clapping, both hands up)
- One model handles all

### 4. **Simplified Workflow**
- Single extract → train → run pipeline
- No confusion about which files to use
- Cleaner project structure

---

## 📁 File Structure

```
ISL-Gesture-Translator/
├── dataset/                          # Training images
│   ├── hello/
│   ├── yes/
│   └── ...
│
├── extract_features_flexible.py      # Extract 126 features
├── train_model_flexible.py           # Train flexible model
├── app_flexible.py                   # Run flexible app
│
├── X_data_flexible.npy               # Training features (126 dim)
├── y_labels_flexible.npy             # Training labels
│
├── gesture_model_flexible.pkl        # Trained model
└── scaler_flexible.pkl               # Feature scaler
```

---

## 🎯 Quick Start Commands

```bash
# 1. Extract features (1 or 2 hands)
python extract_features_flexible.py

# 2. Train model (close plot window when it appears)
python train_model_flexible.py

# 3. Run app
streamlit run app_flexible.py
```

---

## 🔧 Technical Details

### Padding Strategy

```python
# In extract_features_flexible.py
if num_hands == 1:
    all_features.extend([0.0] * 63)  # Pad with zeros
elif num_hands == 2:
    pass  # Already have 126 features
```

### Model Configuration

```python
# SVM with optimized parameters
model = SVC(
    kernel="rbf",
    probability=True,
    C=10,
    gamma='scale'
)
```

### MediaPipe Configuration

```python
# Support up to 2 hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
```

---

## 🆚 When to Use Which System

### Use Flexible Model When:
- ✅ You have gestures using 1 or 2 hands
- ✅ You want a single unified system
- ✅ You want automatic hand detection
- ✅ You're starting fresh

### Use Old System When:
- ✅ All your gestures use exactly 1 hand
- ✅ You already have a trained model working
- ✅ You want maximum simplicity
- ✅ You don't need 2-hand gestures

---

## 🎓 Training Tips

### For Best Results:

1. **Balanced Dataset**
   - Record similar number of samples per gesture
   - Aim for 100+ samples per gesture

2. **Mixed Hand Counts**
   - Some gestures with 1 hand
   - Some gestures with 2 hands
   - Model learns to handle both

3. **Good Lighting**
   - Consistent lighting across images
   - Clear hand visibility

4. **Varied Backgrounds**
   - Different backgrounds help generalization
   - Avoid overfitting to one background

---

## 🐛 Troubleshooting

### Issue: Low Accuracy
**Solution:** 
- Check if dataset is balanced
- Ensure good quality images
- Increase training samples per gesture

### Issue: Model Confuses 1-hand and 2-hand Gestures
**Solution:**
- Make sure gestures are visually distinct
- Add more training samples
- Check if lighting is consistent

### Issue: Slow Prediction
**Solution:**
- Reduce prediction buffer size
- Increase confidence threshold
- Use faster computer/GPU

---

## 📈 Expected Performance

With good training data:
- **Accuracy**: 95-99%
- **Inference Speed**: 30+ FPS
- **Confidence**: 80-95% for clear gestures
- **Hands Detection**: Reliable for 1-2 hands

---

## 🎉 Summary

The flexible model provides:
- ✅ Single unified system
- ✅ Automatic 1 or 2 hand detection
- ✅ Smart padding strategy
- ✅ High accuracy (99%+)
- ✅ Easy to use and maintain

**You now have a complete flexible ISL gesture recognition system!**