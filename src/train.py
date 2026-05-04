from dataset import load_dataset
from model import build_model
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping,  ModelCheckpoint
import os, random, numpy as np, tensorflow as tf

# SEED block
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)



# load data
X, y = load_dataset("../data/processed")

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))

# build model
model = build_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
# early stopping
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

ckpt = ModelCheckpoint(
    "../outputs/best_model.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# =========================
# TRAIN MODEL
# =========================
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, ckpt],
    class_weight=class_weights,
    verbose=1
)

# =========================
# 📊 PLOTS (ADD HERE)
# =========================
import matplotlib.pyplot as plt

# Accuracy plot
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Accuracy vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.savefig("../outputs/accuracy_plot.png")
plt.show()

# Loss plot
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title("Loss vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("../outputs/loss_plot.png")
plt.show()

# =========================
# EVALUATION
# =========================
loss, acc = model.evaluate(X_test, y_test)
print("Final Accuracy:", acc)

# =========================
# SAVE MODEL
# =========================
model.save("../outputs/model.h5")