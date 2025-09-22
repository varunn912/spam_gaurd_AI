# prepare_data.py
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import os

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def create_realistic_spam_dataset():
    """Create a more realistic spam dataset"""
    
    # Extended spam messages
    spam_messages = [
        "Congratulations! You've won $1000! Click here to claim your prize now!",
        "URGENT: Your account will be suspended. Verify now by clicking this link!",
        "FREE! Call now to claim your free iPhone! Limited time offer!",
        "WINNER! You have been selected for a cash prize of $5000!",
        "Get rich quick! Make money from home! No experience needed!",
        "You have won a lottery! Claim your prize by sending your details!",
        "Limited time offer! 90% discount on all products! Act now!",
        "Your credit card has been charged! Click here to dispute the charge!",
        "FREE VIAGRA! No prescription needed! Order now!",
        "Make $5000 per week working from home! No skills required!",
        "Your account will be closed! Verify your identity immediately!",
        "Congratulations! You are our lucky winner! Claim your gift card!",
        "FREE MONEY! Click here to get rich quick!",
        "URGENT: Update your account information to avoid suspension!",
        "You have inherited $1 million! Contact us to claim your inheritance!",
        "Get a loan with no credit check! Apply now!",
        "FREE GIFT! Limited time offer! Click here to claim yours!",
        "Your package delivery failed! Click here to reschedule delivery!",
        "Win a new car! Enter our contest now!",
        "Make money online! Work from home opportunity!",
        "Your subscription will be cancelled! Renew now!",
        "FREE TRIAL! No credit card required!",
        "Congratulations! You've been selected for a special offer!",
        "URGENT: Security alert on your account! Verify now!",
        "Get paid to take surveys! Start earning today!",
        "FREE iPhone! Limited stock available!",
        "You have a new voicemail! Click here to listen!",
        "Win big in our casino! No deposit bonus!",
        "Your warranty is about to expire! Extend now!",
        "FREE consultation! Expert advice available!"
    ]
    
    # Extended ham (legitimate) messages
    ham_messages = [
        "Hey, are we still meeting for lunch tomorrow at 1 PM?",
        "Thanks for the birthday wishes! Hope you have a great day!",
        "Reminder: Your appointment is scheduled for 3 PM today.",
        "Can you pick up milk and bread on your way home?",
        "The project deadline has been extended to next Friday.",
        "Happy birthday! Hope you have a wonderful celebration!",
        "Meeting scheduled for tomorrow at 10 AM in conference room A.",
        "Thanks for your help with the presentation yesterday.",
        "Please review the attached document and let me know your thoughts.",
        "Don't forget about our dinner reservation tonight at 7 PM.",
        "The quarterly report is due by Friday. Please submit it on time.",
        "Hope you're feeling better! Let me know if you need anything.",
        "Can we reschedule our meeting to Thursday instead?",
        "The new policy document has been uploaded to the shared drive.",
        "Please confirm your attendance for the team building event.",
        "Your order has been shipped and will arrive in 2-3 business days.",
        "Thank you for your prompt response to my previous email.",
        "The conference call is scheduled for 2 PM EST tomorrow.",
        "Please find the updated budget spreadsheet attached.",
        "Looking forward to seeing you at the conference next week.",
        "The system maintenance will be performed this weekend.",
        "Your password will expire in 7 days. Please update it soon.",
        "The training session has been moved to the main auditorium.",
        "Please submit your timesheet by end of day Friday.",
        "The new software update is now available for download.",
        "Thank you for your feedback on the proposal.",
        "The client meeting has been rescheduled to next Tuesday.",
        "Please review the contract and return the signed copy.",
        "The team lunch is planned for Friday at noon.",
        "Your annual performance review is scheduled for next month."
    ]
    
    # Create balanced dataset
    data = {
        'label': ['spam'] * len(spam_messages) + ['ham'] * len(ham_messages),
        'message': spam_messages + ham_messages
    }
    
    return pd.DataFrame(data)

def preprocess_text(text):
    """Preprocess text for ML"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespaces
    text = ' '.join(text.split())
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    
    # Stemming
    stemmer = PorterStemmer()
    words = [stemmer.stem(word) for word in words]
    
    return ' '.join(words)

def main():
    # Create directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Create dataset
    print("Creating spam dataset...")
    df = create_realistic_spam_dataset()
    
    # Add more samples by duplicating with slight variations
    df_expanded = pd.concat([df] * 10, ignore_index=True)  # Multiply by 10 for more data
    
    print(f"Created dataset with {len(df_expanded)} samples")
    print(f"Spam messages: {len(df_expanded[df_expanded['label'] == 'spam'])}")
    print(f"Ham messages: {len(df_expanded[df_expanded['label'] == 'ham'])}")
    
    # Save original data
    df_expanded.to_csv('data/spam.csv', index=False)
    print("Saved original data to data/spam.csv")
    
    # Preprocess messages
    print("Preprocessing messages...")
    df_expanded['processed_message'] = df_expanded['message'].apply(preprocess_text)
    
    # Save processed data
    df_expanded.to_csv('data/processed_data.csv', index=False)
    print("Saved processed data to data/processed_data.csv")
    
    print("\nDataset summary:")
    print(df_expanded.head())
    print(f"\nDataset shape: {df_expanded.shape}")

if __name__ == "__main__":
    main()