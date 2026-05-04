import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from dataset import load_dataset
from sklearn.model_selection import train_test_split

# emotion labels (IMPORTANT)
labels = ["neutral", "happy", "sad", "angry", "fear"]

# load dataset
X, y = load_dataset("../data/processed")

# same split as training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# load best model
model = tf.keras.models.load_model("../outputs/best_model.keras")

# predictions
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# =========================
# 📊 CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("../outputs/confusion_matrix.png")
plt.show()

# =========================
# 📄 CLASSIFICATION REPORT
# =========================
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=labels))