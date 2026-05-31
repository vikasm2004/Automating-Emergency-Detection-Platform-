# Automating Emergency Detection Platform

## Project Overview

The Automating Emergency Detection Platform is a Flask-based web application that analyzes user text messages for emergency and emotional distress signals. It uses NLP preprocessing, machine learning sentiment classification, keyword matching, location extraction via Selenium, and Twilio SMS notification to simulate an intelligent emergency alert system.

The application is designed to detect emergency-related content in user input, identify the sentiment of the message, and send SMS alerts to predefined phone numbers when a serious event is detected.

---

## Key Features

- Flask web interface for text input and result display
- Preprocessing pipeline using NLTK and regular expressions
- TF-IDF vectorization and Naive Bayes classifier for sentiment prediction
- Keyword matching for emergency-related terms
- Location retrieval via Selenium from a location site
- Language detection and translation to English if input is not already English
- SMS notification through Twilio for emergency alerts
- Performance metrics printed in console: accuracy, AUC, confusion matrix, precision, recall, F1

---

## Project Components

- `integrated_app.py`: Main Flask application and core logic
- `templates/integrated_index.html`: Home page with text input form
- `templates/integrated_result.html`: Result page showing sentiment and emergency status
- `dataset/newData.txt`: Sentiment dataset used for training the Naive Bayes model
- `dataset/keywords.txt`: List of emergency and negative sentiment keywords for rule-based detection
- `static/styles.css`, `static/styles2.css`: Stylesheets used by the web pages

---

## How It Works

1. The user submits text via the web form on the `/` page.
2. The application uses Selenium to fetch the browser-based location from `https://my-location.org/`.
3. Language detection checks whether the text is in English.
4. Non-English input is translated to English.
5. The input is cleaned and stemmed using NLTK.
6. A TF-IDF vectorizer converts the text into numerical features.
7. The trained `MultinomialNB` model predicts sentiment.
8. The text is also scanned for emergency keywords and term-specific alerts.
9. If an emergency condition is met, a Twilio SMS is sent to appropriate phone numbers.
10. The results are displayed back to the user in `integrated_result.html`.

---

## Dataset Details

- `dataset/newData.txt`: A tab-separated file with two columns: `target` and `text`.
  - `target` is the sentiment label (0 or 1).
  - `text` contains raw sentences used to train the sentiment classifier.
- `dataset/keywords.txt`: A comma-separated list of emergency-related and negative sentiment words.
  - These keywords trigger additional alert handling.

Note: The dataset appears to be derived from movie review sentiment records, and the model is trained on textual sentiment data.

---

## Installation

### Prerequisites

- Python 3.12
- Google Chrome installed
- ChromeDriver (automatically downloaded by `webdriver_manager`)

### Python Dependencies

Install the required packages with pip:

```bash
pip install flask pandas numpy nltk scikit-learn twilio langdetect mtranslate selenium webdriver-manager
```

### NLTK Setup

Before running the app, download required NLTK resources:

```bash
python -m nltk.downloader punkt
```

---

## Running the Application

1. Open a terminal in the project folder.
2. Run the application:

```bash
python integrated_app.py
```

3. Open your browser and visit:

```text
http://127.0.0.1:5000/
```

4. Enter a message into the form and submit.

---

## Important Notes

- The Twilio credentials and phone numbers in `integrated_app.py` are hard-coded. For production, replace them with environment variables or secure configuration.
- Location detection depends on Selenium and the `my-location.org` page. Network access and browser compatibility are required.
- The SMS send function will attempt to send real messages if valid credentials are present.
- The dataset used for the classifier is simple and may not be robust for real-world emergency detection.

---

## Project Structure

```text
Automating Emergency Detection Platform/
│
├── integrated_app.py
├── README.md
├── dataset/
│   ├── keywords.txt
│   └── newData.txt
├── static/
│   ├── styles.css
│   └── styles2.css
└── templates/
    ├── integrated_index.html
    └── integrated_result.html
```

---

## Suggested Report Sections

1. Introduction
2. Problem Statement
3. Solution Approach
4. System Architecture
5. Data Sources and Preprocessing
6. Model Training
7. Keyword-based Emergency Detection
8. Notification System
9. User Interface
10. Evaluation and Metrics
11. Limitations
12. Future Work
13. Conclusion

---

## Future Improvements

- Replace hard-coded SMS credentials with secure environment variables.
- Add user authentication and session tracking.
- Improve model training with a larger, domain-specific emergency dataset.
- Add voice or audio-based emergency input.
- Use geolocation APIs instead of Selenium page scraping.
- Enhance UI/UX for mobile and desktop users.

---

## Contact

For questions or enhancements, inspect `integrated_app.py` and the web templates in `templates/`.
