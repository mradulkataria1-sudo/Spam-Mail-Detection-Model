# 📧 Spam Mail Detection using Machine Learning

An end-to-end NLP + Machine Learning application that detects whether an email or SMS is **Spam** or **Ham (Not Spam)** in real time — achieving **97.67% accuracy** and **AUC of 0.9855**.

Built as part of my internship at **InternPe**.

---

## 📊 Dataset

`mail_data.csv` — Real SMS/Email spam dataset containing:
- **5,572 messages** (4,825 Ham, 747 Spam)
- 2 columns: `Category` (spam/ham), `Message` (raw text)

---

## 🧹 Text Preprocessing Pipeline

```
Raw Text
  ↓ Lowercase
  ↓ Remove URLs, numbers, punctuation
  ↓ Tokenize
  ↓ Remove Stopwords (NLTK)
  ↓ Porter Stemming
  ↓ TF-IDF Vectorization (5,000 features, unigrams + bigrams)
Clean Feature Vector
```

**Why TF-IDF?** It gives higher weight to words that appear frequently in a message but rarely across all messages — much more informative than simple word count (Bag-of-Words).

---

## 🤖 Models Compared

| Model | Accuracy | AUC |
|---|---|---|
| Naive Bayes | 97.67% | 0.9798 |
| Logistic Regression | 96.68% | 0.9837 |
| Linear SVM | 98.12% | 0.9817 |
| **Random Forest** | **97.67%** | **0.9855** ✅ |

**Random Forest** selected as the final model (highest AUC).

---

## 🚀 Run Locally

```bash
# 1. Install dependencies
pip install flask pandas numpy scikit-learn nltk matplotlib seaborn

# 2. Run the app
python app.py

# 3. Open in browser
http://127.0.0.1:5000
```

---

## 📁 File Structure

```
Spam_Mail_Detection/
├── app.py                # Flask web app
├── train_model.ipynb     # Full ML training notebook
├── spam_model.pkl        # Trained Random Forest model
├── spam_tfidf.pkl        # Fitted TF-IDF vectorizer
├── spam_meta.json        # Model name, accuracy, AUC
├── mail_data.csv         # Raw email/SMS dataset
├── requirements.txt      # Python dependencies
└── templates/
    └── index.html        # Web UI
```

---

## 🧪 Sample Predictions

| Message | Result |
|---|---|
| "WINNER!! You've been selected for a £1000 prize! Call now!" | 🚨 SPAM (79.1%) |
| "Hey, are we still meeting for lunch tomorrow?" | ✅ HAM (100%) |
| "FREE entry! Txt WIN to 80085. 3 chances to win £500!" | 🚨 SPAM (87%) |
| "Please find attached the Q3 report." | ✅ HAM (98%) |

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · NLTK · Scikit-learn · TF-IDF · Flask · HTML/CSS/JS

---

## 🙏 Acknowledgement

Built as part of my internship at **[InternPe](https://www.linkedin.com/company/internpe/)**.  
Dataset: [SMS Spam Collection Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
