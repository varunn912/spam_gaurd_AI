# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import nltk
import re
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def load_and_prepare_data():
    """Load and prepare the dataset"""
    # Check if processed data exists
    if os.path.exists('data/processed_data.csv'):
        print("Loading existing processed data...")
        df = pd.read_csv('data/processed_data.csv')
    else:
        print("Processed data not found. Please run prepare_data.py first.")
        return None, None
    
    # Remove any rows with missing data
    df = df.dropna()
    
    # Prepare features and labels
    X = df['processed_message']
    y = df['label'].map({'ham': 0, 'spam': 1})
    
    return X, y

def main():
    print("Starting model training...")
    
    # Load data
    X, y = load_and_prepare_data()
    if X is None:
        return
    
    print(f"Dataset loaded with {len(X)} samples")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Vectorize text using TF-IDF
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train multiple models
    print("Training models...")
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_score = 0
    best_name = ''
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy
        print(f'{name} Accuracy: {accuracy:.4f}')
        
        if accuracy > best_score:
            best_score = accuracy
            best_model = model
            best_name = name
    
    print(f'\nBest Model: {best_name} with accuracy: {best_score:.4f}')
    
    # Save best model and vectorizer
    print("Saving model and vectorizer...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/spam_classifier.pkl')
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
    
    print('Model and vectorizer saved successfully!')
    
    # Print detailed classification report for best model
    y_pred_best = best_model.predict(X_test_tfidf)
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_best, target_names=['Ham', 'Spam']))

if __name__ == "__main__":
    main()