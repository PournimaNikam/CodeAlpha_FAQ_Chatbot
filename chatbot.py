
import streamlit as st
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQs
with open("faqs.json", "r") as f:
    faqs = json.load(f)

questions = list(faqs.keys())
answers = list(faqs.values())

# Convert text to vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)

st.title("🤖 FAQ Chatbot")
st.write("Ask any question related to the CodeAlpha Internship")

user_question = st.text_input("Your Question:")

if st.button("Ask"):
    if user_question.strip() == "":
        st.warning("Please enter a question.")
    else:
        user_vector = vectorizer.transform([user_question])
        similarity = cosine_similarity(user_vector, faq_vectors)
        index = similarity.argmax()

        st.success("Answer:")
        st.write(answers[index])
