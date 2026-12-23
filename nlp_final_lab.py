"""
NLP FINAL LAB - BEGINNER LEVEL
Project: NewsSense - Multiclass News Text Classification

This program follows all six tasks in the NLP Final Lab document:
1. Text preprocessing
2. Bag of Words and TF-IDF
3. POS tagging and Named Entity Recognition
4. Multiclass text classification using NewsSense (4 categories)
5. Model evaluation
6. Save files needed to run the Streamlit application

FIRST TIME SETUP (run these commands in Terminal / Command Prompt):
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm

THEN RUN:
    python nlp_final_lab.py

The program downloads the selected 20 Newsgroups data through scikit-learn
when it is run for the first time. Internet is required for that first run.
"""

import re
import string
import joblib
import pandas as pd
import nltk
import spacy

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# ---------------------------------------------------------
# 0. DOWNLOAD REQUIRED NLTK DATA
# ---------------------------------------------------------
print("\nSTEP 0: Checking required language resources...")

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# ---------------------------------------------------------
# 1. TEXT PREPROCESSING
# ---------------------------------------------------------
def preprocess_text(text):
    """Clean one text document using beginner-friendly steps."""

    # Convert all letters to lowercase
    text = text.lower()

    # Remove web links and email addresses
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove numbers and punctuation using regular expressions
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization: split sentence into individual words
    words = text.split()

    # Remove stop words and very short words, then lemmatize
    clean_words = []
    for word in words:
        if word not in stop_words and len(word) > 2:
            clean_words.append(lemmatizer.lemmatize(word))

    # Join words back into one cleaned sentence
    return " ".join(clean_words)


print("\nSTEP 1: TEXT PREPROCESSING")
sample_text = (
    "NASA scientists are studying planets and stars. "
    "The researchers are working in Houston in 2026!"
)
cleaned_sample = preprocess_text(sample_text)

print("Original text:")
print(sample_text)
print("\nCleaned text:")
print(cleaned_sample)
print("\nTokens:")
print(cleaned_sample.split())


# ---------------------------------------------------------
# 2. TEXT REPRESENTATION: BAG OF WORDS AND TF-IDF
# ---------------------------------------------------------
print("\nSTEP 2: TEXT REPRESENTATION")

documents = [
    "The cat is playing in the garden.",
    "The dog is playing in the park.",
    "The cat and dog are friendly animals."
]

# Clean each sentence before numerical representation
clean_documents = [preprocess_text(doc) for doc in documents]

# Bag of Words counts how often each word appears
bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(clean_documents)

print("\nBag of Words feature names:")
print(bow_vectorizer.get_feature_names_out())
print("Bag of Words matrix:")
print(bow_matrix.toarray())

# TF-IDF gives importance scores to words
tfidf_demo = TfidfVectorizer()
tfidf_matrix = tfidf_demo.fit_transform(clean_documents)

print("\nTF-IDF feature names:")
print(tfidf_demo.get_feature_names_out())
print("TF-IDF matrix:")
print(tfidf_matrix.toarray().round(3))


# ---------------------------------------------------------
# 3. LINGUISTIC ANALYSIS: POS TAGGING AND NER
# ---------------------------------------------------------
print("\nSTEP 3: POS TAGGING AND NAMED ENTITY RECOGNITION")

# spaCy language model must be installed using the command above
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise SystemExit(
        "\nspaCy English model is missing. Run this command:\n"
        "python -m spacy download en_core_web_sm\n"
        "Then run this Python file again."
    )

linguistic_text = (
    "NASA scientist Alice Johnson visited Houston on Monday. "
    "She discussed a new space mission with researchers."
)
doc = nlp(linguistic_text)

print("\nInput text:")
print(linguistic_text)

print("\nPart-of-Speech (POS) Tags:")
for token in doc:
    print(token.text, " --> ", token.pos_, "(", token.tag_, ")")

print("\nNamed Entities (NER):")
if doc.ents:
    for entity in doc.ents:
        print(entity.text, " --> ", entity.label_)
else:
    print("No named entities were identified.")


# ---------------------------------------------------------
# 4. MULTICLASS TEXT CLASSIFICATION: NEWS SENSE PROJECT
# ---------------------------------------------------------
print("\nSTEP 4: NEWSENSE MULTICLASS TEXT CLASSIFICATION")
print("Loading the four selected 20 Newsgroups categories...")

categories = [
    "rec.autos",
    "rec.sport.baseball",
    "sci.med",
    "sci.space"
]

# Remove headers, footers and quoted text to focus on article content
news_data = fetch_20newsgroups(
    subset="all",
    categories=categories,
    remove=("headers", "footers", "quotes"),
    shuffle=True,
    random_state=42
)

X = pd.Series(news_data.data, name="text")
y = pd.Series(news_data.target, name="class_id")
class_names = list(news_data.target_names)

# Remove empty text rows
data = pd.DataFrame({"text": X, "class_id": y})
data["text"] = data["text"].fillna("").astype(str)
data = data[data["text"].str.strip() != ""].copy()
data["class_name"] = data["class_id"].map(
    {i: name for i, name in enumerate(class_names)}
)

print("\nDataset shape:", data.shape)
print("\nClass distribution:")
print(data["class_name"].value_counts())

# Preprocess text for an easy-to-see demonstration.
# For the NewsSense model, TF-IDF itself also performs lowercase and stop-word
# removal. We use the same cleaned text for training and prediction.
print("\nCleaning news text. This may take a little time...")
data["clean_text"] = data["text"].apply(preprocess_text)

# Remove rows that became empty after cleaning
data = data[data["clean_text"].str.strip() != ""].copy()

X = data["clean_text"]
y = data["class_name"]

# 80% training data and 20% testing data; stratify preserves class balance
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# TF-IDF converts text into numerical values.
# It is fitted on training data only to avoid data leakage.
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000,
    min_df=2
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF training matrix shape:", X_train_tfidf.shape)
print("TF-IDF testing matrix shape:", X_test_tfidf.shape)

# Train three models used in the NewsSense project
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Linear SVM": LinearSVC()
}

results = []
trained_models = {}

for model_name, model in models.items():
    print("\nTraining:", model_name)
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)
    trained_models[model_name] = model

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro Precision": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_test, predictions, average="macro", zero_division=0
        )
    })

results_df = pd.DataFrame(results).sort_values(
    by="Macro F1", ascending=False
)

print("\nModel comparison:")
print(results_df.to_string(index=False))

# Select the model with the highest macro F1-score
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]
final_predictions = best_model.predict(X_test_tfidf)

print("\nSelected model:", best_model_name)

# Save files required by the Streamlit application
joblib.dump(best_model, "best_model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(class_names, "class_names.joblib")

print("\nSaved: best_model.joblib")
print("Saved: vectorizer.joblib")
print("Saved: class_names.joblib")


# ---------------------------------------------------------
# 5. MODEL EVALUATION
# ---------------------------------------------------------
print("\nSTEP 5: MODEL EVALUATION")

accuracy = accuracy_score(y_test, final_predictions)
precision = precision_score(
    y_test, final_predictions, average="macro", zero_division=0
)
recall = recall_score(
    y_test, final_predictions, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, final_predictions, average="macro", zero_division=0
)

print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1-score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test, final_predictions, target_names=class_names, zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, final_predictions))

print("\nSimple interpretation:")
print("- Accuracy shows the overall proportion of correct predictions.")
print("- Precision shows how reliable the predicted categories are.")
print("- Recall shows how many actual items of each category were found.")
print("- Macro F1 is the average F1-score across all categories.")
print("- A higher score generally indicates better performance.")


# ---------------------------------------------------------
# 6. NEW TEXT PREDICTIONS AND DEPLOYMENT FILES
# ---------------------------------------------------------
print("\nSTEP 6: PREDICTIONS FOR NEW TEXT")

new_texts = [
    "The car engine needs repair and the mechanic checked the brakes.",
    "The baseball team won the match after scoring several runs.",
    "Doctors are studying a new treatment for heart disease.",
    "Astronauts are preparing for a mission to explore Mars."
]

new_clean_texts = [preprocess_text(text) for text in new_texts]
new_features = vectorizer.transform(new_clean_texts)
new_predictions = best_model.predict(new_features)

for text, prediction in zip(new_texts, new_predictions):
    print("\nText:", text)
    print("Predicted category:", prediction)

print("\nAll six lab tasks have been executed.")
print("To demonstrate deployment, run the Streamlit app using:")
print("streamlit run app.py")
