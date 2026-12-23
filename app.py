"""
NewsSense Streamlit application.
Run after nlp_final_lab.py has created the three .joblib files:
    streamlit run app.py
"""

import streamlit as st
import joblib

st.set_page_config(page_title="NewsSense", page_icon="📰")
st.title("NewsSense - News Category Predictor")
st.write("Enter a news-related text and the model will predict its category.")

try:
    model = joblib.load("best_model.joblib")
    vectorizer = joblib.load("vectorizer.joblib")
    class_names = joblib.load("class_names.joblib")
except FileNotFoundError:
    st.error("Model files are missing. First run: python nlp_final_lab.py")
    st.stop()

user_text = st.text_area(
    "Enter your news text:",
    placeholder="Example: Scientists are preparing a mission to Mars..."
)

if st.button("Predict Category"):
    if user_text.strip():
        features = vectorizer.transform([user_text])
        prediction = model.predict(features)[0]
        st.success("Predicted category: " + str(prediction))
    else:
        st.warning("Please enter some text first.")

st.subheader("Try an example")
examples = {
    "Cars": "The car engine and brakes need repair.",
    "Baseball": "The baseball team won the match after scoring runs.",
    "Medicine": "Doctors are studying a new treatment for heart disease.",
    "Space": "Astronauts are preparing for a mission to explore Mars."
}
for label, example in examples.items():
    st.write("**" + label + ":** " + example)
