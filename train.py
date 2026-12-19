# Fruit Type and Ripeness Classification - Training (CNN)
# Same steps as the course activities (Activity 5 CNN, Activity 10 Dropout).

# 1. Import libraries
import os
import json
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from PIL import Image

# 2. Settings
DATA_DIR = "dataset"          # dataset/<class_name>/image files
IMG_SIZE = 64                 # every image is resized to 64 x 64
EPOCHS = 40
SEED = 42
os.makedirs("artifacts", exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 3. Load the dataset (one folder per class, e.g. apple_ripe)
class_names = sorted(
    d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))
)
print("Classes:", class_names)
print("Number of classes:", len(class_names))

train_images, train_labels = [], []
val_images, val_labels = [], []
test_images, test_labels = [], []

for label, name in enumerate(class_names):
    folder = os.path.join(DATA_DIR, name)
    files = sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if len(files) < 10:
        raise ValueError(f"Class {name} has only {len(files)} images. Add more.")
    random.shuffle(files)

    # Split each class: 70% train, 15% validation, 15% test
    n_train = int(len(files) * 0.70)
    n_val = int(len(files) * 0.15)

    for i, f in enumerate(files):
        img = Image.open(os.path.join(folder, f)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.uint8)
        if i < n_train:
            train_images.append(arr)
            train_labels.append(label)
        elif i < n_train + n_val:
            val_images.append(arr)
            val_labels.append(label)
        else:
            test_images.append(arr)
            test_labels.append(label)

train_images = np.array(train_images)
train_labels = np.array(train_labels)
val_images = np.array(val_images)
val_labels = np.array(val_labels)
test_images = np.array(test_images)
test_labels = np.array(test_labels)

# 4. Explore the dataset
print("Training images shape:", train_images.shape)
print("Validation images shape:", val_images.shape)
print("Testing images shape:", test_images.shape)

# 5. Display the first 25 training images
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i])
    plt.xlabel(class_names[train_labels[i]], fontsize=8)
plt.tight_layout()
plt.savefig("artifacts/sample_images.png")
plt.close()

# 6. Normalize pixel values between 0 and 1
train_images = train_images / 255.0
val_images = val_images / 255.0
test_images = test_images / 255.0

# 7. Build the CNN model
model = models.Sequential()
model.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)))
model.add(layers.Conv2D(32, (3, 3), activation="relu"))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation="relu"))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation="relu"))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation="relu"))
model.add(layers.Dropout(0.5))                  # regularization (Activity 10)
model.add(layers.Dense(len(class_names)))       # output layer (logits)
model.summary()

# 8. Compile the model
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# 9. Train the model (validation set is separate from the test set)
history = model.fit(
    train_images, train_labels,
    epochs=EPOCHS,
    validation_data=(val_images, val_labels),
)

# 10. Compare the last training and validation accuracy
last_train_acc = history.history["accuracy"][-1]
last_val_acc = history.history["val_accuracy"][-1]
print("Last training accuracy:", last_train_acc)
print("Last validation accuracy:", last_val_acc)
if last_train_acc >= 0.80 and last_val_acc >= 0.80:
    print("Good Fit")
else:
    print("Not Good Fit")

# 11. Evaluate the model on the test set
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print("\nTest loss:", test_loss)
print("Test accuracy:", test_acc)

# 12. Plot training vs validation accuracy and loss
plt.figure()
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("artifacts/accuracy.png")
plt.close()

plt.figure()
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("artifacts/loss.png")
plt.close()

# 13. Confusion matrix and per-class results on the test set
logits = model.predict(test_images)
predicted = np.argmax(logits, axis=1)
cm = tf.math.confusion_matrix(
    test_labels, predicted, num_classes=len(class_names)
).numpy()

plt.figure(figsize=(10, 10))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=90)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted label")
plt.ylabel("True label")
for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout()
plt.savefig("artifacts/confusion_matrix.png")
plt.close()

print("\nClass                 Precision  Recall   F1")
for i, name in enumerate(class_names):
    tp = cm[i, i]
    precision = tp / cm[:, i].sum() if cm[:, i].sum() > 0 else 0.0
    recall = tp / cm[i, :].sum() if cm[i, :].sum() > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    print(f"{name:20s}  {precision:.2f}      {recall:.2f}    {f1:.2f}")

# 14. Save the model and the class names for the Streamlit app
model.save("artifacts/fruit_model.keras")
with open("artifacts/class_names.json", "w") as f:
    json.dump(class_names, f)
print("\nSaved model and class names in the artifacts folder.")
