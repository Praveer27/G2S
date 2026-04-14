# Two-Hand Detection Guide

## Current Status

Your current model is configured for **SINGLE HAND** detection only:
- `max_num_hands=1` in [`app.py`](app.py:46)
- Model trained on 63 features (21 landmarks × 3 coordinates for ONE hand)
- Works with gestures performed with one hand

## Can It Detect Both Hands?

**Short Answer:** The MediaPipe detector CAN see both hands, but your current model only processes ONE hand at a time.

**What This Means:**
- ✅ MediaPipe will detect both hands in the frame
- ✅ You can see both hand skeletons drawn on screen
- ❌ The model only classifies gestures from ONE hand
- ❌ Two-hand gestures (like "thank you" requiring both hands) won't work properly

## Two Options for Two-Hand Support

### Option 1: Enable Two-Hand Detection (Simple - Already Done!)

I've created [`app_two_hands.py`](app_two_hands.py) that:
- Detects up to 2 hands simultaneously
- Shows how many hands are detected
- Processes each hand independently
- Still uses your existing single-hand model

**To test it:**
```bash
streamlit run app_two_hands.py
```

**What you'll see:**
- Both hands detected and drawn on screen
- "Hands: 2" indicator when both hands visible
- Each hand classified independently using the single-hand model
- Works well if your gestures only need one hand

**Limitations:**
- Can't recognize gestures that require BOTH hands together
- Each hand is classified separately (not as a combined gesture)

### Option 2: Train a True Two-Hand Model (Advanced)

For gestures that require both hands working together (like ISL "thank you", "sorry", etc.), you need to:

1. **Collect two-hand gesture data**
2. **Extract features from BOTH hands** (126 features total)
3. **Train a new model** on two-hand gestures

## How to Create a Two-Hand Model

### Step 1: Modify Feature Extraction

Create `extract_features_two_hands.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2)

dataset_path = "dataset_two_hands"

X = []
y = []

for label in os.listdir(dataset_path):
    label_path = os.path.join(dataset_path, label)
    
    for img_name in os.listdir(label_path):
        img_path = os.path.join(label_path, img_name)
        
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
            # Extract features from BOTH hands
            features = []
            
            for hand_landmarks in results.multi_hand_landmarks:
                wrist = hand_landmarks.landmark[0]
                
                for lm in hand_landmarks.landmark:
                    features.append(lm.x - wrist.x)
                    features.append(lm.y - wrist.y)
                    features.append(lm.z)
            
            # Now features has 126 values (63 per hand)
            if len(features) == 126:
                X.append(features)
                y.append(label)

np.save("X_data_two_hands.npy", np.array(X))
np.save("y_labels_two_hands.npy", np.array(y))

print(f"Feature extraction done: {len(X)} samples")
```

### Step 2: Record Two-Hand Gestures

Modify `record_dataset.py` to ensure both hands are visible:

```bash
mkdir dataset_two_hands
python record_dataset.py
# Enter gesture name (e.g., "thank_you_two_hands")
# Make sure BOTH hands are visible in frame
# Press 'S' to save images
```

### Step 3: Train Two-Hand Model

Use the same `train_model.py` but with two-hand data:

```python
# Modify train_model.py to load two-hand data
X = np.load("X_data_two_hands.npy")
y = np.load("y_labels_two_hands.npy")
# ... rest of training code
```

### Step 4: Update App for Two-Hand Model

Modify the app to extract 126 features when both hands are present.

## Comparison: Single Hand vs Two Hands

| Feature | Single Hand | Two Hands (Option 1) | Two Hands (Option 2) |
|---------|-------------|---------------------|---------------------|
| Hands detected | 1 | 2 | 2 |
| Features extracted | 63 | 63 (per hand) | 126 (both hands) |
| Gesture types | One-hand only | One-hand only | Combined two-hand |
| Model complexity | Simple | Simple | Complex |
| Training data needed | Less | Less | More |
| Examples | "hello", "yes", "help" | Same | "thank you", "sorry" |

## Recommended Approach

**For most ISL gestures:**
1. Start with [`app_two_hands.py`](app_two_hands.py) - it can detect both hands
2. Use single-hand gestures that work with one hand
3. The app will show both hands but classify each independently

**For true two-hand gestures:**
1. Create a separate dataset for two-hand gestures
2. Train a dedicated two-hand model
3. Use a hybrid approach: single-hand model for one-hand gestures, two-hand model for two-hand gestures

## Testing Two-Hand Detection

Run the two-hand version:
```bash
streamlit run app_two_hands.py
```

**What to expect:**
- You'll see "Hands: 1" or "Hands: 2" on screen
- Both hands will have skeleton overlays
- Each hand gets classified independently
- Works great for gestures that only need one hand

## Common ISL Gestures by Hand Count

**Single Hand:**
- Hello (wave)
- Yes (thumbs up)
- No (index finger side to side)
- Help (open palm)
- Stop (palm forward)
- Come (beckoning)
- Go (pointing)

**Two Hands Required:**
- Thank you (hand from chin forward)
- Sorry (fist circling on chest)
- Please (circular motion on chest)
- Love (crossed arms on chest)
- Friend (interlocked fingers)

## Next Steps

1. **Test current setup:**
   ```bash
   streamlit run app_two_hands.py
   ```

2. **If you need true two-hand gestures:**
   - Create `dataset_two_hands/` folder
   - Record gestures with both hands visible
   - Modify feature extraction for 126 features
   - Train a new model

3. **Hybrid approach (recommended):**
   - Keep current model for single-hand gestures
   - Add a separate two-hand model for two-hand gestures
   - App detects hand count and uses appropriate model