##Implementing Feed forward Neural Network with keras and tensorflow. 

##1. Import the necessary packages 

##2. Load the training and testing data(MNIST) 

##3. Define the network architecture using keras

##4. Train the model using SGD 

##5. Evaluate the network 

##6. Plot the training loss and accuracy

##0. Install Required Libraries:
%pip install tensorflow numpy matplotlib

##1. Import the Necessary Packages
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

##2. Load the Training and Testing Data (MNIST)
# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize the dataset
x_train = x_train / 255.0
x_test = x_test / 255.0

# Display dataset shapes
print("Training Data:", x_train.shape)
print("Testing Data:", x_test.shape)

##3. Define the Network Architecture Using Keras
# Define Feedforward Neural Network
model = keras.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Display model summary
model.summary()

##4. Train the Model Using SGD
# Compile the model using SGD
model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

##5. Evaluate the Network
# Evaluate the model
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

##6. Plot the Training Loss and Accuracy
# Plot training loss and accuracy
plt.figure(figsize=(12, 5))

# Plot training loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot training accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()
