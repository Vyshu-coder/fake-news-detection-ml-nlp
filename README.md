# 📰 Fake News Detection using NLP & Machine Learning

This project detects whether a news article is **Fake** or **Real** using
Natural Language Processing (NLP) and a Logistic Regression classifier.

The model is trained on real-world news datasets and uses **TF-IDF**
vectorization for text feature extraction.

---

## 🚀 Project Overview

Fake news spreads misinformation and impacts public opinion.
This project aims to automatically classify news articles as:

- 🔴 Fake News
- 🟢 Real News

using Machine Learning and NLP techniques.

---

## 📂 Dataset

The dataset contains two CSV files:

- `Fake.csv` → Fake news articles  
- `True.csv` → Real news articles  

Each file contains news content under the **text** column.

Labels:
- `0` → Fake News  
- `1` → Real News  

---

## ⚙️ Tech Stack

- Python
- Pandas, NumPy
- NLTK (Stopwords)
- TF-IDF Vectorizer
- Logistic Regression
- Matplotlib & Seaborn (Visualization)
- Scikit-learn

---

## 🧹 Text Preprocessing

Steps applied to news text:
- Convert text to lowercase
- Remove URLs
- Remove special characters & numbers
- Remove stopwords
- Token cleanup

---

## 🧠 Model Used

- **Logistic Regression**
- Feature extraction using **TF-IDF**
- Train-test split: `80% / 20%`

---

## 📊 Model Evaluation

The model is evaluated using:
- Accuracy Score
- Classification Report
- Confusion Matrix
- ROC Curve & AUC Score

---

## 🔍 Prediction Example

```python
predict_news("Government launches new AI policy for universities")
