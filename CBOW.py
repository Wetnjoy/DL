##Implement the Continuous Bag of Words (CBOW) Model. Stages can be: 

#a. Data preparation 

#b. Generate training data 

#c. Train model 

#d. Output

##0.Install Required Libraries
%pip install tensorflow numpy matplotlib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


##a. Data Preparation
# Sample text
text = """machine learning is a part of artificial intelligence
machine learning helps computers learn from data
deep learning is a part of machine learning"""

# Convert text to lowercase and split into words
words = text.lower().split()

# Create vocabulary
vocab = sorted(set(words))
word_to_id = {word: i for i, word in enumerate(vocab)}
id_to_word = {i: word for word, i in word_to_id.items()}

# Vocabulary size
vocab_size = len(vocab)

##b. Generate Training Data
# Define context window size
window_size = 2

X = []
y = []

# Generate context-target pairs
for i in range(window_size, len(words) - window_size):

    context = (
        words[i-window_size:i] +
        words[i+1:i+window_size+1]
    )

    target = words[i]

    X.append([word_to_id[w] for w in context])
    y.append(word_to_id[target])

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

print("Training Data Shape:", X.shape)
print("Target Shape:", y.shape)

# Display sample
print("Context:", [id_to_word[i] for i in X[0]])
print("Target:", id_to_word[y[0]])

##c. Train the Model
# Define CBOW model
model = keras.Sequential([
    layers.Input(shape=(2 * window_size,)),
    layers.Embedding(input_dim=vocab_size, output_dim=10),
    layers.GlobalAveragePooling1D(),
    layers.Dense(vocab_size, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# Train model
history = model.fit(
    X,
    y,
    epochs=200,
    verbose=0
)

print("Model Training Completed!")

##d. Output
# Predict target word using context words
context_words = ["machine", "learning", "a", "part"]

# Convert context words to IDs
context_ids = np.array([
    [word_to_id[w] for w in context_words]
])

# Predict the target word
prediction = model.predict(context_ids, verbose=0)

# Get predicted word ID
predicted_id = np.argmax(prediction)

# Convert ID to word
predicted_word = id_to_word[predicted_id]

print("Context Words:", context_words)
print("Predicted Target Word:", predicted_word)

# Display training accuracy
print("Final Training Accuracy:", history.history['accuracy'][-1])

print("Vocabulary:", vocab)
print("Vocabulary Size:", vocab_size)
