from flask import Flask, render_template, request
import tensorflow as tf
import joblib
import re
import string
import nltk


from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("model/fake_news_model.keras")

# Load tokenizer
tokenizer = joblib.load("model/tokenizer.pkl")

stop_words = set(stopwords.words("english"))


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


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    cleaned = clean_text(news)

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(sequence, maxlen=300)

    probability = float(model.predict(padded, verbose=0)[0][0])

    if probability >= 0.5:
        result = "🟢 Real News"
        confidence = probability * 100
    else:
        result = "🔴 Fake News"
        confidence = (1 - probability) * 100

    return render_template(
        "result.html",
        news=news,
        result=result,
        confidence=round(confidence, 2)
    )
@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/about")
def about():
    return render_template("about.html")
import threading
import webbrowser

def open_browser():
    webbrowser.open("http://127.0.0.1:5000", new=2)

if __name__ == "__main__":
    threading.Timer(2, open_browser).start()
    app.run(debug=True, use_reloader=False)