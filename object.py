##Object detection using Transfer Learning of CNN architectures
#a. Load in a pre-trained CNN model trained on a large dataset
#b. Freeze parameters (weights) in model’s lower convolutional layers
#c. Add custom classifier with several layers of trainable parameters to model
#d. Train classifier layers on training data available for task
#e. Fine-tune hyper parameters and unfreeze more layers as needed

##Required Library Installation
%pip install tensorflow numpy matplotlib

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
import numpy as np
import matplotlib.pyplot as plt

##a. Load a Pre-trained CNN Model Trained on a Large Dataset
# Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Use a smaller dataset for faster training
x_train = x_train[:5000]
y_train = y_train[:5000]
x_test = x_test[:1000]
y_test = y_test[:1000]

# Normalize labels to 1D
y_train = y_train.flatten()
y_test = y_test.flatten()

# Load pre-trained MobileNetV2
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(96, 96, 3)
)

print("Pre-trained model loaded successfully!")

##b. Freeze Parameters (Weights) in the Model's Lower Convolutional Layers
# Freeze all layers of the pre-trained model
base_model.trainable = False

print("Pre-trained layers are frozen.")

##c. Add a Custom Classifier with Trainable Layers
# Create custom classification model
inputs = keras.Input(shape=(32, 32, 3))

# Resize CIFAR-10 images
x = layers.Resizing(96, 96)(inputs)

# Preprocess images for MobileNetV2
x = layers.Rescaling(scale=2.0, offset=-1.0)(x)

# Extract features using pre-trained CNN
x = base_model(x, training=False)

# Add custom classifier
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(10, activation='softmax')(x)

# Create final model
model = keras.Model(inputs, outputs)

model.summary()

##d. Train Classifier Layers on Available Training Data

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train custom classifier
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

print("Initial training completed!")

##e. Fine-tune Hyperparameters and Unfreeze More Layers
# Unfreeze pre-trained model
base_model.trainable = True

# Freeze all except last 20 layers
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

# Compile with smaller learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.00001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Fine-tune model
history_fine = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)




