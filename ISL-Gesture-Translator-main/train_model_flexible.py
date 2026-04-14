import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 60)
print("FLEXIBLE MODEL TRAINING (1 or 2 Hands)")
print("=" * 60)

# -------------------------
# Load dataset
# -------------------------

X = np.load("X_data_flexible.npy")
y = np.load("y_labels_flexible.npy")

print(f"\nDataset loaded:")
print(f"  Shape: {X.shape}")
print(f"  Features per sample: {X.shape[1]} (126 = 63 × 2 hands)")
print(f"  Total samples: {X.shape[0]}")
print(f"  Unique gestures: {len(set(y))}")

# -------------------------
# Scale features
# -------------------------

print("\nScaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# Train test split
# -------------------------

print("Splitting dataset (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"  Training samples: {len(X_train)}")
print(f"  Testing samples: {len(X_test)}")

# -------------------------
# Train model
# -------------------------

print("\nTraining SVM model...")
model = SVC(
    kernel="rbf",
    probability=True,
    C=10,
    gamma='scale'
)

model.fit(X_train, y_train)
print("  ✓ Model trained successfully")

# -------------------------
# Predictions
# -------------------------

print("\nEvaluating model...")
y_pred = model.predict(X_test)

# -------------------------
# Accuracy
# -------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print(f"MODEL ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("=" * 60)

# -------------------------
# Precision Recall F1
# -------------------------

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------
# Confusion Matrix
# -------------------------

print("Generating confusion matrix...")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_,
    cbar_kws={'label': 'Count'}
)

plt.xlabel("Predicted", fontsize=12)
plt.ylabel("Actual", fontsize=12)
plt.title("Confusion Matrix - Flexible Model (1 or 2 Hands)", fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

print("  ✓ Confusion matrix generated")
print("\n⚠️  Close the plot window to continue...")

plt.show()

# -------------------------
# Save model
# -------------------------

print("\nSaving model and scaler...")
pickle.dump(model, open("gesture_model_flexible.pkl", "wb"))
pickle.dump(scaler, open("scaler_flexible.pkl", "wb"))

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print("\nFiles saved:")
print("  • gesture_model_flexible.pkl")
print("  • scaler_flexible.pkl")
print(f"\nModel Performance:")
print(f"  • Accuracy: {accuracy*100:.2f}%")
print(f"  • Supports: 1 or 2 hands")
print(f"  • Feature dimension: 126 (63 per hand)")
print(f"  • Gestures: {len(model.classes_)}")
print("\nNext step: python app_flexible.py")
print("=" * 60)

# Made with Bob
