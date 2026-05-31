# All the modules work on 3.12.0 version of python

from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, precision_score, f1_score, recall_score
import re
from nltk.stem import PorterStemmer
from twilio.rest import Client
import sys
from langdetect import detect
from mtranslate import translate

from selenium import webdriver
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
import time


# Function to get user location using Selenium
def get_location_by_browser():
    try:
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--use-fake-ui-for-media-stream")

        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)

        driver.get("https://my-location.org/")
        time.sleep(5)

        lat = driver.find_element(By.ID, "latitude").text
        lon = driver.find_element(By.ID, "longitude").text

        driver.quit()

        if lat and lon:
            maps_link = f"https://www.google.com/maps?q={lat},{lon}"
            address = f"Lat: {lat}, Lon: {lon}"
            return address, maps_link
        else:
            return "Location not found", None

    except Exception as e:
        print(f"Selenium location error: {str(e)}")
        return "Location not found", None


# Define preprocess_text function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = nltk.word_tokenize(text)
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    preprocessed_text = ' '.join(tokens)
    return preprocessed_text


df = pd.read_csv('dataset\\newData.txt', sep='\t', names=['target', 'text'])

df['text'] = df['text'].apply(preprocess_text)

vectorizer = TfidfVectorizer(stop_words='english')

y = df.target
X = vectorizer.fit_transform(df.text)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

alpha = 1.0
clf_nb = MultinomialNB(alpha=alpha)
clf_nb.fit(X_train, y_train)

with open('dataset\\keywords.txt', 'r') as file:
    keywords = [word.strip() for line in file for word in line.split(',')]


app = Flask(__name__)


def send_sms_notification(message, to_number='+916366518661'):
    account_sid = ''
    auth_token = ''
    from_phone_number = ''

    client = Client(account_sid, auth_token)

    try:
        message = client.messages.create(
            body=message,
            from_=from_phone_number,
            to=to_number
        )
        print(f"SMS sent to {to_number}: {message.sid}")
    except Exception as e:
        print(f"Failed to send SMS: {str(e)}")


def analyze_sentiment(input_text, user_address, maps_link):
    text_lower = input_text.lower()

    emergency_message = f"""EMERGENCY ALERT!

Message: {input_text}

Location: {user_address}
Google Maps: {maps_link}
"""

    # ambulance / fire truck / labour / fire → 9632754866
    if 'ambulance' in text_lower or 'fire truck' in text_lower or 'labour' in text_lower:
        send_sms_notification(emergency_message, to_number='+919632754866')
        return None, emergency_message

    elif 'fire' in text_lower:
        send_sms_notification(emergency_message, to_number='+919632754866')
        return None, emergency_message

    # police / thief / robber / robbing → 6366518661
    elif 'police' in text_lower or 'thief' in text_lower or 'robber' in text_lower or 'robbing' in text_lower:
        send_sms_notification(emergency_message, to_number='+916366518661')
        return None, emergency_message

    for keyword in keywords:
        if keyword in input_text:
            send_sms_notification(f"""Negative sentiment detected!

Message: {input_text}

Location: {user_address}
Google Maps: {maps_link}
""")
            return 0, None

    sentiment_nb = clf_nb.predict(vectorizer.transform([input_text]))

    if sentiment_nb[0] == 0:
        send_sms_notification(f"""Negative sentiment detected!

Message: {input_text}

Location: {user_address}
Google Maps: {maps_link}
""")

    return sentiment_nb[0], None


y_pred = clf_nb.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2%}')
print('AUC:', roc_auc_score(y_test, y_pred))
conf_matrix = confusion_matrix(y_test, y_pred)
print('Confusion Matrix:')
print(np.array2string(conf_matrix, separator=', '))
print('Precision:', precision_score(y_test, y_pred))
print('Recall:', recall_score(y_test, y_pred))
print('F1:', f1_score(y_test, y_pred))


@app.route('/')
def index():
    return render_template('integrated_index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():

    if request.method == 'POST':

        user_address, maps_link = get_location_by_browser()

        text_input = request.form['text_input']
        result_lang = detect(text_input)

        if result_lang != 'en':
            translate_text = translate(text_input, 'en')
        else:
            translate_text = text_input

        predicted_sentiment, emergency_message = analyze_sentiment(
            translate_text,
            user_address,
            maps_link
        )

        if predicted_sentiment == 1:
            sentiment_label = "Positive sentiment"
            professional_message = "Have a Happy day! (: "
        else:
            sentiment_label = "Negative sentiment"
            professional_message = "Do not worry! Stay STRONG. Your help is on the way."

        return render_template(
            'integrated_result.html',
            text_input=text_input,
            sentiment_label=sentiment_label,
            professional_message=professional_message,
            emergency_message=emergency_message
        )

    send_sms_notification("Clicks Detected: Sending emergency message.")
    return render_template(
        'integrated_result.html',
        text_input="Clicks Detected (NO VOICE INPUT)",
        sentiment_label="Dis-Stress Signal Sent",
        professional_message="STAY CALM, HELP IS ON THE WAY!"
    )


if __name__ == '__main__':
    app.run(debug=True)