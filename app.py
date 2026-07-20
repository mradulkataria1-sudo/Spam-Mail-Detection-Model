"""
app.py — Spam Mail Detection Flask Web App
Detects whether an email/SMS is SPAM or HAM (not spam)
in real time using a trained ML model + TF-IDF.

Run:
    python app.py
Open http://127.0.0.1:5000
"""

import pickle
import json
import re
import numpy as np
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load model, TF-IDF vectorizer, meta info
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('spam_tfidf.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('spam_meta.json') as f:
    meta = json.load(f)

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [ps.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)


@app.route('/')
def index():
    return render_template('index.html', meta=meta)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        message = data.get('message', '').strip()
        if not message:
            return jsonify({'error': 'Please enter an email or message.'}), 400
        if len(message) < 5:
            return jsonify({'error': 'Message too short to analyse.'}), 400

        cleaned = preprocess_text(message)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]

        if hasattr(model, 'predict_proba'):
            prob_spam = float(model.predict_proba(vec)[0][1])
        else:
            score = model.decision_function(vec)[0]
            prob_spam = float(1 / (1 + np.exp(-score)))

        prob_ham = 1 - prob_spam
        label = 'SPAM' if pred == 1 else 'HAM'

        return jsonify({
            'label':      label,
            'prob_spam':  round(prob_spam * 100, 1),
            'prob_ham':   round(prob_ham * 100, 1),
            'confidence': round(max(prob_spam, prob_ham) * 100, 1),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)
