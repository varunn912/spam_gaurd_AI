# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import re
import nltk
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

app = Flask(__name__, static_url_path='/static')

# Initialize preprocessing tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def create_sample_data():
    """Create sample training data"""
    data = {
        'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam'] * 100,
        'message': [
            'Hey, how are you doing?',
            'Congratulations! You have won $1000! Click here now!',
            'Meeting scheduled for tomorrow at 3 PM',
            'URGENT! Your account will be suspended. Click here immediately!',
            'Can you pick up milk on your way home?',
            'FREE! Call now to claim your prize!',
            'Project deadline extended to next week',
            'WINNER! You have been selected for a cash prize!',
            'Thanks for the help yesterday',
            'LIMITED TIME OFFER! Act now or lose forever!'
        ] * 100
    }
    return pd.DataFrame(data)

def preprocess_text(text):
    """Preprocess text for prediction"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [stemmer.stem(word) for word in words]
    return ' '.join(words)

def train_model_if_needed():
    """Train model if model files don't exist"""
    model_path = 'models/spam_classifier.pkl'
    vectorizer_path = 'models/tfidf_vectorizer.pkl'
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
            print("Model loaded successfully!")
            return model, vectorizer
        except:
            print("Corrupted model files, retraining...")
    
    print("Training model...")
    os.makedirs('models', exist_ok=True)
    
    # Create sample data
    df = create_sample_data()
    df['processed_message'] = df['message'].apply(preprocess_text)
    
    # Prepare features and labels
    X = df['processed_message']
    y = df['label'].map({'ham': 0, 'spam': 1})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    
    # Train model
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    
    # Save model and vectorizer
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    
    print("Model trained and saved successfully!")
    return model, vectorizer

# Load or train model
model, vectorizer = train_model_if_needed()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        message = data.get('message', '')
        
        if not message:
            return jsonify({'error': 'No message provided'}), 400
        
        processed_message = preprocess_text(message)
        message_vector = vectorizer.transform([processed_message])
        prediction = model.predict(message_vector)[0]
        probabilities = model.predict_proba(message_vector)[0]
        confidence = max(probabilities)
        
        return jsonify({
            'prediction': int(prediction),
            'confidence': float(confidence),
            'message': message
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': True})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)