import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report
from nltk.corpus import stopwords
from sklearn.metrics import confusion_matrix,roc_curve,auc
nltk.download("stopwords")
fake_df=pd.read_csv(r"C:\Users\madal\Downloads\archive (4)\News _dataset\Fake.csv")
true_df=pd.read_csv(r"C:\Users\madal\Downloads\archive (4)\News _dataset\True.csv")
print(fake_df)
print(true_df)
fake_df["label"]=0
true_df["label"]=1
fake_df=fake_df[["text", "label"]]
true_df=true_df[["text", "label"]]
print("After label:", fake_df)
print("After label:", true_df)
df=pd.concat([fake_df,true_df],axis=0)
df=df.sample(frac=1).reset_index(drop=True)
print(df)
stop_words = set(stopwords.words("english"))
print(stop_words)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text
df["text"] = df["text"].apply(clean_text)
print(df["text"])
plt.figure(figsize=(6,4))
sns.countplot(x=df["label"])
plt.xticks([0,1], ["Fake News", "Real News"])
plt.title("Class Distribution")
plt.xlabel("News Type")
plt.ylabel("Count")
plt.show()
X = df["text"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
model = LogisticRegression()
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
print(y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
def predict_news(text):
    text = clean_text(text)
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)
    return "REAL NEWS 🟢" if prediction[0] == 1 else "FAKE NEWS 🔴"
print(predict_news("Government launches new AI policy for universities"))
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fake", "Real"],
            yticklabels=["Fake", "Real"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()
y_prob = model.predict_proba(X_test_vec)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]
top_fake = sorted(zip(coefficients, feature_names))[:10]
top_real = sorted(zip(coefficients, feature_names), reverse=True)[:10]
print(top_fake)
print(top_real)
print("\nTop words indicating FAKE news:")
for coef, word in top_fake:
    print(word)
print("\nTop words indicating REAL news:")
for coef, word in top_real:
    print(word)