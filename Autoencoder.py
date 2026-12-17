## Use Autoencoder to implement anomaly detection. Build the model by using 
#a. Import required libraries 
#b. Upload/access the dataset 
#c. Encoder converts it into latent representation 
#d. Decoder networks convert it back to the original input 
#e. Compile the models with Optimizer, Loss, and Evaluation

##0.Install Required Libraries
%pip install tensorflow numpy matplotlib scikit-learn

##a. Import Required Libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, classification_report

##b. Upload / Access the Dataset
# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Flatten images into 784 features
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Train only on normal images (digit 0)
normal_train = x_train[y_train == 0]

# Prepare normal and anomalous test data
y_test_anomaly = (y_test != 0).astype(int)

print("Training Data:", normal_train.shape)
print("Testing Data:", x_test.shape)

##c. Encoder Converts Input into Latent Representation
# Encoder model
encoder = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu')
])

encoder.summary()

##d. Decoder Converts Latent Representation Back to Original Input
# Decoder model
decoder = keras.Sequential([
    layers.Input(shape=(32,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(784, activation='sigmoid')
])

# Combine Encoder and Decoder
autoencoder = keras.Sequential([
    encoder,
    decoder
])

autoencoder.summary()

##e. Compile the Model with Optimizer, Loss, and Evaluation
# Compile autoencoder
autoencoder.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train autoencoder
history = autoencoder.fit(
    normal_train,
    normal_train,
    epochs=10,
    batch_size=256,
    validation_split=0.2
)

# Evaluate model on normal test images
normal_test = x_test[y_test == 0]

loss, mae = autoencoder.evaluate(normal_test, normal_test)

print("Test Loss:", loss)
print("Mean Absolute Error:", mae)

##optional Detect Anomalies
# Reconstruct training images
train_pred = autoencoder.predict(normal_train)

# Calculate reconstruction error
train_error = np.mean((normal_train - train_pred) ** 2, axis=1)

# Set anomaly threshold using training errors
threshold = np.percentile(train_error, 95)

# Reconstruct test images
test_pred = autoencoder.predict(x_test)

# Calculate test reconstruction error
test_error = np.mean((x_test - test_pred) ** 2, axis=1)

# Detect anomalies
predictions = (test_error > threshold).astype(int)

print("Threshold:", threshold)
print("Accuracy:", accuracy_score(y_test_anomaly, predictions))

print(classification_report(
    y_test_anomaly,
    predictions,
    target_names=['Normal', 'Anomaly']
))
