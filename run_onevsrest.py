import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, classification_report

# 1. Load the dataset
dataset_path = 'airy_sample_data.csv'
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}")

print(f"Loading dataset: {dataset_path}...")
data = pd.read_csv(dataset_path)

# Drop rows where review_text or category is NaN
data_df = data[['review_text', 'category']].dropna()

# 2. Group labels for duplicate reviews
print("Grouping labels for multi-label classification...")
def get_all_label(x_train, y_train):
    y_train_set = []
    sent = x_train[0]
    X_train_set = [sent]
    labels = []
    for i in range(len(x_train)):
        if sent != x_train[i]:
            if len(labels) > 0:
                y_train_set.append(labels)
            sent = x_train[i]
            X_train_set.append(sent)
            labels = []
        labels.append(y_train[i])
    # Append the last set of labels
    if len(labels) > 0:
        y_train_set.append(labels)
    return X_train_set, y_train_set

X_raw = list(data_df['review_text'])
y_raw = list(data_df['category'])

X_train_set, y_train_set = get_all_label(X_raw, y_raw)

# Create DataFrame for train
df_train = pd.DataFrame(list(zip(X_train_set, y_train_set)), columns=['review', 'labels'])

# 3. Multi-label binarizer
mlb = MultiLabelBinarizer()
y_bin = mlb.fit_transform(df_train['labels'])
df_y = pd.DataFrame(y_bin, columns=mlb.classes_)
df_train = df_train.join(df_y).drop(columns=['labels'])

# 4. Train-Test split (same as notebook: test_size=0.2, random_state=42)
print("Splitting dataset into train and test sets...")
train, test = train_test_split(df_train, random_state=42, test_size=0.2, shuffle=True)
X_train = list(train.review)
X_test = list(test.review)

# 5. Build and train Pipeline using LinearSVC (One-vs-Rest)
print("Training LinearSVC (One-vs-Rest) with TF-IDF Vectorizer...")
classes = mlb.classes_
sum_f1 = 0
predictions = {}

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', OneVsRestClassifier(LinearSVC())),
])

# We fit the pipeline for each class individually as done in the notebook
for c in classes:
    pipeline.fit(X_train, train[c])
    pred = pipeline.predict(X_test)
    predictions[c] = pred
    f1 = f1_score(test[c], pred, zero_division=0)
    sum_f1 += f1

mean_f1 = sum_f1 / len(classes)
print("\n--- Evaluation Results ---")
print(f"Number of classes: {len(classes)}")
print(f"Average F1-score across classes: {mean_f1:.4f}")

# Convert test truth and predictions to numpy arrays for overall metrics
y_true = test[classes].values
y_pred = np.column_stack([predictions[c] for c in classes])

print("\nClassification Report (Micro/Macro averages):")
print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
