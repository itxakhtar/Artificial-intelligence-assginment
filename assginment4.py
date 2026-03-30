import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# ------------------- DATA COLLECTION -------------------
sample_reviews = [
    "I love this product! It's amazing and works great",
    "Terrible service, very disappointing experience",
    "This is okay, nothing special",
    "Excellent quality, very happy with it",
    "Worst product ever, I hate it",
    "Good value for money",
    "Not bad, but could be better",
    "Amazing video, learned a lot",
    "Poor design, not satisfied",
    "I am neutral about this"
] * 100  # 1000 reviews

df = pd.DataFrame(sample_reviews, columns=['comment'])

# ------------------- TARGET VARIABLE -------------------
def assign_sentiment(text):
    text = text.lower()
    if any(word in text for word in ['love', 'great', 'excellent', 'amazing', 'happy', 'good']):
        return 'positive'
    elif any(word in text for word in ['worst', 'terrible', 'disappointing', 'bad', 'hate', 'poor']):
        return 'negative'
    else:
        return 'neutral'

df['sentiment'] = df['comment'].apply(assign_sentiment)

# ------------------- DATA EXPLORATION -------------------
df['comment_length'] = df['comment'].apply(len)
sns.histplot(df['comment_length'], bins=30)
plt.show()
sns.countplot(x='sentiment', data=df)
plt.show()

# ------------------- NLP PREPROCESSING -------------------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['clean_comment'] = df['comment'].apply(preprocess_text)

# ------------------- FEATURE EXTRACTION -------------------
bow_vectorizer = CountVectorizer()
X_bow = bow_vectorizer.fit_transform(df['clean_comment'])

tfidf_vectorizer = TfidfVectorizer()
X_tfidf = tfidf_vectorizer.fit_transform(df['clean_comment'])

y = df['sentiment']

# ------------------- TRAIN-TEST SPLIT -------------------
X_train_bow, X_test_bow, y_train, y_test = train_test_split(X_bow, y, test_size=0.2, random_state=42)
X_train_tfidf, X_test_tfidf, _, _ = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

# ------------------- MODEL TRAINING -------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=500),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'SVM': SVC()
}

def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='weighted'),
            'Recall': recall_score(y_test, y_pred, average='weighted'),
            'F1-score': f1_score(y_test, y_pred, average='weighted'),
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    return results

results_bow = evaluate_models(X_train_bow, X_test_bow, y_train, y_test)
results_tfidf = evaluate_models(X_train_tfidf, X_test_tfidf, y_train, y_test)

# ------------------- VISUALIZATION -------------------
def visualize_results(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
    df_res = pd.DataFrame(results).T[metrics]
    df_res.plot(kind='bar', figsize=(10,6))
    plt.title(title)
    plt.ylim(0,1)
    plt.show()

visualize_results(results_bow, "Bag of Words Model Performance")
visualize_results(results_tfidf, "TF-IDF Model Performance")

# ------------------- HYPERPARAMETER TUNING -------------------
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3, scoring='accuracy')
grid.fit(X_train_tfidf, y_train)
best_rf = grid.best_estimator_
y_pred_rf = best_rf.predict(X_test_tfidf)
print("Best Random Forest after GridSearchCV")
print(classification_report(y_test, y_pred_rf))

# ------------------- COMPARISON -------------------
def compare_models(results_bow, results_tfidf):
    df_bow = pd.DataFrame(results_bow).T[['Accuracy','F1-score']]
    df_tfidf = pd.DataFrame(results_tfidf).T[['Accuracy','F1-score']]
    print("Bag of Words:")
    print(df_bow)
    print("\nTF-IDF:")
    print(df_tfidf)

compare_models(results_bow, results_tfidf)