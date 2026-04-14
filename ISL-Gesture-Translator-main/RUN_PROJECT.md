# 🚀 ISL Gesture Translator - Quick Start Guide

## Prerequisites

Make sure you have the conda environment activated:
```bash
conda activate ml
```

## 🎯 Running the Project (Simple Steps)

### Option 1: Run Existing Model (Fastest)

If you already have `gesture_model.pkl` and `scaler.pkl`:

```bash
python app.py
```

This will:
- Open your webcam
- Detect hand gestures in real-time
- Display predictions with confidence scores
- Support text-to-speech

---

### Option 2: Train New Model from Scratch

If you want to retrain the model with your dataset:

#### Step 1: Extract Features from Images
```bash
python extract_features.py
```
- Processes all images in `dataset/` folder
- Creates `X_data.npy` and `y_labels.npy`
- Wait for "Feature extraction done" message

#### Step 2: Train the Model
```bash
python train_model.py
```
- Trains SVM classifier
- Shows accuracy and classification report
- **IMPORTANT**: A plot window will open - close it to continue
- Creates `gesture_model.pkl` and `scaler.pkl`

#### Step 3: Run the Application
```bash
python app.py
```

---

## 📊 Available Applications

### 1. **Standard App** (Single Hand Detection)
```bash
python app.py
```
- Detects 1 hand at a time
- Uses `gesture_model.pkl`
- 63 features per hand

### 2. **Two Hands App** (Dual Hand Detection)
```bash
python app_two_hands.py
```
- Detects up to 2 hands simultaneously
- Uses `gesture_model_two_hands.pkl`
- 126 features (63 per hand)

---

## 🎥 Recording New Training Data

### Record Images for a New Gesture
```bash
python record_training_data.py
```
- Enter gesture name when prompted
- Press 'SPACE' to capture images
- Press 'q' to quit
- Images saved to `dataset/[gesture_name]/`

After recording:
1. Run `python extract_features.py`
2. Run `python train_model.py`
3. Run `python app.py`

---

## 🔧 Troubleshooting

### Issue: MediaPipe Error
```
AttributeError: module 'mediapipe' has no attribute 'solutions'
```
**Solution**: Downgrade MediaPipe
```bash
pip install mediapipe==0.10.14
```

### Issue: Port 5000 Already in Use
**Solution**: The project uses port 5001 by default (already configured)

### Issue: Training Script Hangs
**Cause**: Matplotlib plot window is open
**Solution**: Close the confusion matrix plot window to continue

### Issue: Scikit-learn Version Warning
```
InconsistentVersionWarning: Trying to unpickle estimator
```
**Solution**: Retrain the model with your current scikit-learn version:
```bash
python train_model.py
```

---

## 📁 Important Files

| File | Purpose |
|------|---------|
| `app.py` | Main application (single hand) |
| `app_two_hands.py` | Two hands detection app |
| `extract_features.py` | Extract features from images |
| `train_model.py` | Train the SVM model |
| `record_training_data.py` | Record new gesture images |
| `gesture_model.pkl` | Trained model file |
| `scaler.pkl` | Feature scaler |
| `dataset/` | Training images folder |

---

## 🎮 Using the Application

### Controls
- **ESC**: Quit application
- **SPACE**: Clear sentence (in some versions)
- **Webcam**: Must be connected and working

### What You'll See
1. Live webcam feed
2. Hand landmarks overlay
3. Predicted gesture name
4. Confidence score
5. Sentence builder (accumulated gestures)

### Tips for Best Results
- Good lighting is essential
- Keep hand in frame
- Clear background helps
- Hold gesture steady for 1-2 seconds
- Distance: 1-2 feet from camera

---

## 🔄 Complete Workflow

```
1. Record Data
   └─> python record_training_data.py

2. Extract Features
   └─> python extract_features.py

3. Train Model
   └─> python train_model.py
   └─> Close plot window when it appears

4. Run Application
   └─> python app.py
```

---

## 📊 Current Model Performance

Based on your latest training:
- **Accuracy**: 99.84%
- **Dataset**: 3,077 samples
- **Gestures**: 16 classes
- **Model**: SVM with RBF kernel

---

## 🆘 Need Help?

1. Check that conda environment is activated: `conda activate ml`
2. Verify webcam is working
3. Ensure all required files exist (gesture_model.pkl, scaler.pkl)
4. Check Python version: `python --version` (should be 3.12)
5. Reinstall dependencies: `pip install -r requirements.txt`

---

## 🎯 Quick Commands Summary

```bash
# Activate environment
conda activate ml

# Run the app (most common)
python app.py

# Retrain model
python extract_features.py && python train_model.py

# Record new gestures
python record_training_data.py
```

**That's it! You're ready to use the ISL Gesture Translator! 🎉**