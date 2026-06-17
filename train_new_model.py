import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
import joblib

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, 'restaurant_absa_data.csv')
    
    print(f"Loading dataset: {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    # Preprocessing
    df = df.dropna(subset=['review_text', 'category'])
    
    # Transform labels to list
    print("Grouping labels for multi-label classification...")
    df['labels'] = df['category'].apply(lambda x: [label.strip() for label in x.split(',') if label.strip()])
    
    # Binarize labels
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(df['labels'])
    
    X = df['review_text']
    
    # Split Data
    print("Splitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create Pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=10000)),
        ('clf', OneVsRestClassifier(LinearSVC(class_weight='balanced'), n_jobs=1)),
    ])
    
    # Train
    print("Training LinearSVC (One-vs-Rest) with TF-IDF Vectorizer...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    predictions = pipeline.predict(X_test)
    f1 = f1_score(y_test, predictions, average='macro')
    
    print("\n--- Evaluation Results ---")
    print(f"Number of classes: {len(mlb.classes_)}")
    print(f"Macro F1-score across classes: {f1:.4f}")
    
    print("\nClassification Report (Micro/Macro averages):")
    print(classification_report(y_test, predictions, target_names=mlb.classes_))
    
    # Save Model
    model_path = os.path.join(base_dir, 'absa_model.pkl')
    mlb_path = os.path.join(base_dir, 'mlb.pkl')
    
    print(f"\nSaving model and label binarizer to: {model_path} and {mlb_path}...")
    joblib.dump(pipeline, model_path)
    joblib.dump(mlb, mlb_path)
    print("Saved successfully.")

if __name__ == '__main__':
    main()
