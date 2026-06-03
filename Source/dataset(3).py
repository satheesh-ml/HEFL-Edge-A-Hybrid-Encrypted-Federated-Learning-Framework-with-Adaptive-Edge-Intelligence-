import os
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# =====================================================
# CONFIG (IMPORTANT FIX)
# =====================================================

main_folder = "FEMNIST_Extracted"

IMG_SIZE = 32   # 🔥 REDUCED (CRITICAL FIX)
PATCH_SIZE = 8  # 32/8 = 4x4 = 16 patches only

# =====================================================
# LOAD DATA
# =====================================================

subfolders = sorted([
    f for f in os.listdir(main_folder)
    if os.path.isdir(os.path.join(main_folder, f))
])[:5]

images = []
labels = []

for folder in subfolders:

    folder_path = os.path.join(main_folder, folder)

    for file in os.listdir(folder_path):

        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):

            path = os.path.join(folder_path, file)

            img = cv2.imread(path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(folder)

print("Loaded:", len(images))

# =====================================================
# LABELS
# =====================================================

le = LabelEncoder()
y = le.fit_transform(labels)
num_classes = len(np.unique(y))
y = to_categorical(y, num_classes)

X = np.array(images, dtype=np.uint8)
y = np.array(y)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(y, axis=1)
)

# =====================================================
# TF DATA PIPELINE (SAFE)
# =====================================================

def preprocess(x, y):
    x = tf.cast(x, tf.float32) / 255.0
    return x, y

BATCH_SIZE = 16

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_ds = train_ds.map(preprocess).shuffle(1000).batch(BATCH_SIZE)

test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))
test_ds = test_ds.map(preprocess).batch(BATCH_SIZE)

# =====================================================
# PATCH EMBEDDING (FIX FOR TRANSFORMER)
# =====================================================

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# CNN branch
x1 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
x1 = tf.keras.layers.MaxPooling2D()(x1)
x1 = tf.keras.layers.GlobalAveragePooling2D()(x1)

# =====================================================
# PATCHIFY IMAGE (CRITICAL FIX)
# =====================================================

patches = tf.keras.layers.Conv2D(
    filters=64,
    kernel_size=PATCH_SIZE,
    strides=PATCH_SIZE,
    padding='valid'
)(inputs)

# Now shape = (4,4,64) → only 16 tokens
patches = tf.keras.layers.Reshape((16, 64))(patches)

# =====================================================
# SMALL TRANSFORMER (SAFE)
# =====================================================

attn = tf.keras.layers.MultiHeadAttention(
    num_heads=2,
    key_dim=32
)(patches, patches)

attn = tf.keras.layers.GlobalAveragePooling1D()(attn)

# =====================================================
# FUSION
# =====================================================

x = tf.keras.layers.Concatenate()([x1, attn])

x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =====================================================
# TRAIN
# =====================================================

history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=10
)

# =====================================================
# EVALUATION
# =====================================================

loss, acc = model.evaluate(test_ds)

print("\nFinal Accuracy:", acc * 100)
print("Final Loss:", loss)

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.metrics import precision_score, recall_score, f1_score

# =====================================================
# PREDICTIONS
# =====================================================

y_pred_prob = model.predict(test_ds)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

class_names = le.classes_

# =====================================================
# 1. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =====================================================
# 2. CLASSIFICATION REPORT (PRECISION / RECALL / F1)
# =====================================================

report = classification_report(y_true, y_pred, target_names=class_names)
print("\nClassification Report:\n")
print(report)

# =====================================================
# 3. TRAINING CURVES
# =====================================================

plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Accuracy Curve")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# =====================================================
# 4. ROC CURVE (MULTI-CLASS)
# =====================================================

plt.figure(figsize=(8,6))

for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_test[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC = {roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve (Per Class)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# =====================================================
# 5. PRECISION-RECALL CURVE
# =====================================================

plt.figure(figsize=(8,6))

for i in range(num_classes):
    precision, recall, _ = precision_recall_curve(y_test[:, i], y_pred_prob[:, i])
    plt.plot(recall, precision, label=class_names[i])

plt.title("Precision-Recall Curve (Per Class)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.show()

# =====================================================
# 6. FPR vs TNR (Specificity) PLOT
# =====================================================

fpr_list = []
tnr_list = []

for i in range(num_classes):
    tn, fp, fn, tp = confusion_matrix(y_test[:, i], np.round(y_pred_prob[:, i])).ravel()
    fpr = fp / (fp + tn)
    tnr = tn / (tn + fp)

    fpr_list.append(fpr)
    tnr_list.append(tnr)

plt.figure()
plt.plot(class_names, fpr_list, marker='o', label="FPR")
plt.plot(class_names, tnr_list, marker='s', label="TNR (Specificity)")
plt.title("FPR vs TNR per Class")
plt.xlabel("Class")
plt.ylabel("Rate")
plt.legend()
plt.show()

# =====================================================
# 7. CLASS-WISE METRICS TABLE
# =====================================================

precision = precision_score(y_true, y_pred, average=None)
recall = recall_score(y_true, y_pred, average=None)
f1 = f1_score(y_true, y_pred, average=None)

print("\nClass-wise Performance Metrics:\n")

for i, cls in enumerate(class_names):
    print(f"{cls}: Precision={precision[i]:.3f}, Recall={recall[i]:.3f}, F1={f1[i]:.3f}")

