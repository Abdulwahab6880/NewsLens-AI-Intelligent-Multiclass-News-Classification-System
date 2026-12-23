# NLP Final Lab - Beginner Level

This folder contains a beginner-friendly solution to all six tasks in the NLP Final Lab.

## Project used
NewsSense: four-category multiclass text classification using the 20 Newsgroups dataset:
- rec.autos
- rec.sport.baseball
- sci.med
- sci.space

## Setup
Open Command Prompt or Terminal in this folder and run:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run the complete lab
```bash
python nlp_final_lab.py
```

The script demonstrates preprocessing, BoW, TF-IDF, POS tagging, NER,
multiclass classification, model comparison, evaluation and new predictions.
It also creates:
- best_model.joblib
- vectorizer.joblib
- class_names.joblib

The 20 Newsgroups dataset is downloaded by scikit-learn on the first run,
so an internet connection is needed for that first run.

## Run the Streamlit application (Task 6)
After `nlp_final_lab.py` finishes successfully, run:

```bash
streamlit run app.py
```

A browser window will open. Enter new text and click **Predict Category**.

## Important exam note
The lab document asks students to demonstrate the code and outputs practically.
Run the program yourself and be ready to explain each step. Do not claim a
public deployment unless you have actually deployed the app to Streamlit
Community Cloud.
