import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# load dataset

print("Loading Dataset...")

fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true], axis=0)
data = data.reset_index(drop=True)

data = data.sample(frac=1, random_state=42)

print(data.head())
print("Dataset Loaded Successfully")

# text cleaning


stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans("", "", string.punctuation))

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# apply cleaing
print("Cleaning Text...")

data["text"] = data["text"].apply(clean_text)

print("Cleaning Completed")

# features and labels

data["content"] = data["title"] + " " + data["text"]

X = data["content"]

y = data["label"]

# tokenization

tokenizer = Tokenizer(num_words=10000)

tokenizer.fit_on_texts(X)

X = tokenizer.texts_to_sequences(X)

X = pad_sequences(X, maxlen=300)

#  train test split

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42

)

# -----------------------------
# Build LSTM Model
# -----------------------------

print("Building LSTM Model...")

model = Sequential()

model.add(Embedding(
    input_dim=10000,
    output_dim=128,
    input_length=300
))

model.add(LSTM(128))

model.add(Dropout(0.5))

model.add(Dense(64, activation='relu'))

model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# train the model

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=2,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# evaluate the model


print("\nEvaluating Model...\n")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("Test Accuracy :", accuracy)
print("Test Loss :", loss)

# predictions

predictions = model.predict(X_test)
predictions = (predictions > 0.5).astype(int).flatten()

# confusion matrix

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fake", "Real"],
    yticklabels=["Fake", "Real"]
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig("graphs/confusion_matrix.png")

plt.close()

# accuracy graph

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label="Training Accuracy")

plt.plot(history.history['val_accuracy'], label="Validation Accuracy")

plt.legend()

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title("Training vs Validation Accuracy")

plt.savefig("graphs/accuracy.png", dpi=300)

plt.close()

# loss graph

plt.figure(figsize=(8,5))

plt.plot(history.history['loss'], label="Training Loss")

plt.plot(history.history['val_loss'], label="Validation Loss")

plt.legend()
plt.xlabel("Epoch")

plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.savefig("graphs/loss.png")

plt.close()

# ROC curve
probabilities = model.predict(X_test).flatten()

fpr, tpr, _ = roc_curve(y_test, probabilities)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,6))

plt.plot(fpr, tpr, label="AUC = %0.2f" % roc_auc)

plt.plot([0,1],[0,1],'r--')

plt.legend()

plt.title(f"ROC Curve (AUC = {roc_auc:.2f})")

plt.savefig("graphs/roc_curve.png")

plt.close()

# classification report

report = classification_report(
    y_test,
    predictions
)

print(report)

with open("graphs/classification_report.txt","w") as f:
    f.write(report)
with open("graphs/accuracy.txt", "w") as f:
    f.write(f"Accuracy : {accuracy*100:.2f}%")

# save model

model.save("model/fake_news_model.keras")

joblib.dump(
    tokenizer,
    "model/tokenizer.pkl"
)

print("Model Saved Successfully")