import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Load data
df = pd.read_csv(r"C:/Users/anuka/OneDrive/Documents/Web scrapping/quotes_poc_multi.xls")

st.title("Quote Author Prediction Demo")

# ML preprocessing
X = df['Quote']
y = df['Author']

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train simple model
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)

# Show accuracy
accuracy = model.score(X_test, y_test)
st.write(f"Model accuracy: {accuracy:.2f}")

# User input for prediction
user_input = st.text_area("Enter a quote to predict the author:")

if st.button("Predict Author"):
    user_vec = vectorizer.transform([user_input])
    prediction = model.predict(user_vec)[0]
    st.write(f"Predicted Author: **{prediction}**")
