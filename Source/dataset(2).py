import os
import cv2
import numpy as np
import tensorflow as tf
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ====================================================
# RANDOM SEED (REPRODUCIBLE TRAINING)
# ====================================================

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ====================================================
# LOAD DATASET (UNCHANGED)
# ====================================================

dataset_path = "CIFAR10_Train"

images, labels = [], []

for class_name in os.listdir(dataset_path):

    class_path = os.path.join(dataset_path, class_name)

    if not os.path.isdir(class_path):
        continue

    for img_name in os.listdir(class_path):

        img_path = os.path.join(class_path, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (32, 32))

        images.append(img)
        labels.append(class_name)

X = np.array(images, dtype=np.float32) / 255.0

encoder = LabelEncoder()
y = encoder.fit_transform(labels)

num_classes = len(np.unique(y))
y = to_categorical(y, num_classes)

print("Dataset Shape:", X.shape)

# ====================================================
# TRAIN TEST SPLIT
# ====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)

# ====================================================
# CLIENT CREATION (DETERMINISTIC SPLIT)
# ====================================================

NUM_CLIENTS = 30

idx = np.random.permutation(len(X_train))
X_train, y_train = X_train[idx], y_train[idx]

samples_per_client = len(X_train) // NUM_CLIENTS

client_data = [
    (X_train[i*samples_per_client:(i+1)*samples_per_client],
     y_train[i*samples_per_client:(i+1)*samples_per_client])
    for i in range(NUM_CLIENTS)
]

print("Clients:", len(client_data))

# ====================================================
# STRONG AUGMENTATION
# ====================================================

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.2
)

def augment_data(x, y):
    x_aug, y_aug = [], []

    for i in range(len(x)):
        img = datagen.random_transform(x[i])
        x_aug.append(img)
        y_aug.append(y[i])

    return np.concatenate([x, np.array(x_aug)]), np.concatenate([y, np.array(y_aug)])

# ====================================================
# STRONG CNN MODEL (KEY FOR 90%+)
# ====================================================

def create_model():

    model = Sequential([
        Conv2D(64, (3,3), activation='relu', input_shape=(32,32,3)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(),
        Dropout(0.2),

        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(),
        Dropout(0.3),

        Conv2D(256, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(),

        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# ====================================================
# FEDAVG
# ====================================================

def fedavg(weights_list):
    return [np.mean(layer, axis=0) for layer in zip(*weights_list)]

# ====================================================
# GLOBAL MODEL
# ====================================================

global_model = create_model()

# ====================================================
# FEDERATED TRAINING (EPOCH-WISE)
# ====================================================

EPOCHS = 25   # IMPORTANT FOR HIGH ACCURACY

for epoch in range(EPOCHS):

    print("\n======================")
    print("EPOCH:", epoch + 1)
    print("======================")

    local_weights = []
    selected_clients = 0

    for client_id, (x_client, y_client) in enumerate(client_data):

        if len(x_client) == 0:
            continue

        # augmentation
        x_aug, y_aug = augment_data(x_client, y_client)

        local_model = create_model()
        local_model.set_weights(global_model.get_weights())

        local_model.fit(
            x_aug,
            y_aug,
            epochs=3,
            batch_size=32,
            verbose=0
        )

        local_weights.append(local_model.get_weights())
        selected_clients += 1

    print("Selected Clients:", selected_clients)

    # FEDAVG
    global_model.set_weights(fedavg(local_weights))

    # EVALUATION
    loss, acc = global_model.evaluate(X_test, y_test, verbose=0)
    print("Epoch Accuracy:", round(acc * 100, 2), "%")

# ====================================================
# FINAL RESULT
# ====================================================

loss, acc = global_model.evaluate(X_test, y_test, verbose=1)

print("\n========================")
print("FINAL RESULTS")
print("========================")
print("Loss     :", loss)
print("Accuracy :", acc * 100)
print("========================")