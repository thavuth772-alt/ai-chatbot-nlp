import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('omw-1.4')
import streamlit as st
import json
import random
import nltk
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

lemmatizer = WordNetLemmatizer()

# Load intents
with open("intents.json") as f:
    data = json.load(f)

# Preprocess
def preprocess(text):
    words = word_tokenize(text.lower())
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

# Prepare training data
texts = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        texts.append(preprocess(pattern))
        labels.append(intent["tag"])

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

# Prediction
def predict_intent(text):
    processed = preprocess(text)
    X_test = vectorizer.transform([processed])
    intent = model.predict(X_test)[0]
    confidence = model.predict_proba(X_test).max()
    return intent, confidence

# Chatbot response
def chatbot_response(user_input):
    intent, confidence = predict_intent(user_input)

    response = "Sorry, I didn't understand."

    for i in data["intents"]:
        if i["tag"] == intent:
            response = random.choice(i["responses"])

    return response, confidence

# Streamlit UI
st.title("🤖 AI Chatbot with NLP")

user_input = st.text_input("Type your message:")

if user_input:
    response, conf = chatbot_response(user_input)
    st.write("Bot:", response)
    st.write("Confidence:", conf)
