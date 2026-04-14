import cv2
import mediapipe as mp
import numpy as np
import os

# Initialize MediaPipe Hands with support for up to 2 hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,  # Support up to 2 hands
    min_detection_confidence=0.5
)

dataset_path = "dataset"

X = []
y = []

print("Starting flexible feature extraction (1 or 2 hands)...")
print("=" * 60)

for label in os.listdir(dataset_path):
    
    label_path = os.path.join(dataset_path, label)
    
    if not os.path.isdir(label_path):
        continue
    
    print(f"\nProcessing gesture: {label}")
    
    image_count = 0
    
    for img_name in os.listdir(label_path):
        
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        
        img_path = os.path.join(label_path, img_name)
        
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            
            # Extract features for all detected hands
            all_features = []
            
            for hand_landmarks in results.multi_hand_landmarks:
                
                wrist = hand_landmarks.landmark[0]
                
                hand_features = []
                
                # Extract 21 landmarks × 3 coordinates = 63 features per hand
                for lm in hand_landmarks.landmark:
                    hand_features.append(lm.x - wrist.x)
                    hand_features.append(lm.y - wrist.y)
                    hand_features.append(lm.z)
                
                all_features.extend(hand_features)
            
            # Flexible padding strategy:
            # - If 1 hand detected: 63 features + 63 zeros = 126 features
            # - If 2 hands detected: 63 + 63 = 126 features
            
            num_hands = len(results.multi_hand_landmarks)
            
            if num_hands == 1:
                # Pad with zeros for the second hand
                all_features.extend([0.0] * 63)
            elif num_hands == 2:
                # Already have 126 features
                pass
            
            # Ensure we always have exactly 126 features
            if len(all_features) == 126:
                X.append(all_features)
                y.append(label)
                image_count += 1
    
    print(f"  ✓ Extracted {image_count} samples")

print("\n" + "=" * 60)
print(f"Total samples extracted: {len(X)}")
print(f"Feature dimension: {len(X[0]) if X else 0} (126 = 63 per hand × 2)")
print(f"Number of gestures: {len(set(y))}")

# Save the data
np.save("X_data_flexible.npy", np.array(X))
np.save("y_labels_flexible.npy", np.array(y))

print("\n✅ Feature extraction complete!")
print("   Saved: X_data_flexible.npy, y_labels_flexible.npy")
print("\nNext step: python train_model_flexible.py")

# Made with Bob
