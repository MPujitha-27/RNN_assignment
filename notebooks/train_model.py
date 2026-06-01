import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense,
    Dropout
)

# =====================================
# PARAMETERS
# =====================================

VOCAB_SIZE = 10000
MAX_LENGTH = 200

# =====================================
# LOAD DATASET
# =====================================

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

print("Training Samples :", len(x_train))
print("Testing Samples :", len(x_test))

# =====================================
# PAD SEQUENCES
# =====================================

x_train = pad_sequences(
    x_train,
    maxlen=MAX_LENGTH
)

x_test = pad_sequences(
    x_test,
    maxlen=MAX_LENGTH
)

print("Training Shape :", x_train.shape)
print("Testing Shape :", x_test.shape)

# =====================================
# BUILD RNN MODEL
# =====================================

model = Sequential()

model.add(
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=64,
        input_length=MAX_LENGTH
    )
)

model.add(
    SimpleRNN(
        64,
        activation="tanh"
    )
)

model.add(
    Dropout(0.5)
)

model.add(
    Dense(
        32,
        activation="relu"
    )
)

model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)

# =====================================
# COMPILE
# =====================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# SUMMARY
# =====================================

model.summary()

# =====================================
# TRAIN
# =====================================

history = model.fit(

    x_train,
    y_train,

    epochs=5,

    batch_size=64,

    validation_data=(
        x_test,
        y_test
    )

)

# =====================================
# EVALUATE
# =====================================

loss, accuracy = model.evaluate(
    x_test,
    y_test
)

print("\nTest Accuracy :", accuracy)

# =====================================
# SAVE MODEL FIRST
# =====================================

model.save(
    "../models/rnn_model.h5"
)

print(
    "\n✅ RNN Model Saved Successfully"
)

# =====================================
# ACCURACY GRAPH
# =====================================

plt.figure(figsize=(6,4))

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "RNN Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.legend()

plt.savefig(
    "../models/accuracy_plot.png"
)

plt.close()

# =====================================
# LOSS GRAPH
# =====================================

plt.figure(figsize=(6,4))

plt.plot(
    history.history["loss"],
    label="Train Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "RNN Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.legend()

plt.savefig(
    "../models/loss_plot.png"
)

plt.close()

print(
    "\n📊 Accuracy and Loss graphs saved"
)

# =====================================
# SAMPLE PREDICTIONS
# =====================================

predictions = model.predict(
    x_test[:10]
)

print("\nSample Predictions\n")

for i in range(10):

    sentiment = (
        "Positive 😊"
        if predictions[i] > 0.5
        else "Negative 😞"
    )

    print(
        f"Review {i+1}: {sentiment}"
    )