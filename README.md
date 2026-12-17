# SMS Spam Detection System Using NLP

Streamlit web application classifying SMS messages as **Spam** or **Ham** using NLTK text preprocessing and a pre-trained Scikit-learn classifier.

## How It Works (`app.py`)

1. Preprocesses input text with lowercasing, `nltk.word_tokenize`, stopword removal (`stopwords`), alphanumeric filtering, and `PorterStemmer`.
2. Transforms cleaned text via serialized TF-IDF vectorizer (`vectorizer.pkl`).
3. Predicts spam/ham classification using `model.pkl` inside a Streamlit UI.

## Repository Files

- `app.py` — `SMSSpamDetector` class and Streamlit interface
- `vectorizer.pkl` & `model.pkl` — Serialized NLP vectorizer and classification model
- `sms-spam.csv` — Labeled SMS dataset
- `requirements.txt` — Python dependencies (`streamlit`, `nltk`, `scikit-learn`)

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
