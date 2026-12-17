# 📰 AI Fake News Detection System using NLP and LSTM

An intelligent web application that detects whether a news article is **Fake** or **Real** using **Natural Language Processing (NLP)** and a **Long Short-Term Memory (LSTM)** deep learning model. The system is built with **Python**, **TensorFlow/Keras**, and **Flask**, providing a simple and interactive interface for users.

---

## 📌 Project Overview

Fake news spreads rapidly through online platforms and social media, making it difficult to identify trustworthy information. This project uses NLP techniques to preprocess news text and an LSTM neural network to classify news articles as **Fake** or **Real** with high accuracy.

---

## ✨ Features

- Detects Fake and Real news articles
- NLP-based text preprocessing
- Deep Learning model using LSTM
- User-friendly Flask web interface
- Displays prediction results instantly
- Model performance visualization

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Framework
- Flask

### Deep Learning
- TensorFlow
- Keras

### NLP
- NLTK

### Libraries
- NumPy
- Pandas
- Scikit-learn
- Pickle

### Frontend
- HTML
- CSS
- JavaScript

---

## 📂 Dataset

The model is trained using the **Fake and Real News Dataset** from Kaggle.

Dataset contains:
- Fake News
- True News

After preprocessing, the data is tokenized and converted into numerical sequences before training.

---

## ⚙️ Project Workflow

1. Collect Dataset
2. Data Cleaning
3. Text Preprocessing
4. Tokenization
5. Sequence Padding
6. Train LSTM Model
7. Save Model & Tokenizer
8. Deploy using Flask
9. Predict Fake or Real News

---

## 📁 Project Structure

```
AI-Fake-News-Detection/
│
├── app.py
├── fake_news_model.keras
├── tokenizer.pkl
├── requirements.txt
├── README.md
│
├── templates/
│   ├── index.html
│   ├── result.html
│   ├── performance.html
│   └── about.html
│
├── static/
│   ├── css/
│   ├── js/
│   ├── images/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
└── dataset/
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/YourUsername/AI-Fake-News-Detection.git
```

Move into the project folder

```bash
cd AI-Fake-News-Detection
```

Install required libraries

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| Model | LSTM |
| Optimizer | Adam |
| Loss Function | Binary Cross Entropy |
| Activation Function | Sigmoid |
| Task | Binary Classification |

---

## 📊 Performance

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve

Performance graphs are available in the application.

---

## 📸 Application Screens

- Home Page
- Prediction Result
- Performance Dashboard
- About Page

---

## 🔮 Future Enhancements

- Real-time news verification
- Multilingual fake news detection
- BERT/Transformer-based model
- API integration
- Mobile application support
- Cloud deployment

---

## 👨‍💻 Author

**M. Avinash Varma**

B.Tech Computer Science and Engineering

Lovely Professional University

---

## 📄 License

This project is developed for **educational and academic purposes**.