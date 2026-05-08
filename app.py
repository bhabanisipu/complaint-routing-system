import streamlit as st
import joblib
import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

# Load models
routing_model = joblib.load("../models/routing_model.pkl")

priority_model = joblib.load("../models/priority_model.pkl")

eta_model = joblib.load("../models/eta_model.pkl")

vectorizer = joblib.load("../models/vectorizer.pkl")

# Load dataset
df = pd.read_csv("../data/complaints.csv")

# Load FAISS index
index = faiss.read_index(
    "../models/vector_index.faiss"
)

# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Streamlit UI
st.title("AI Complaint Routing System")

st.write(
    "Enter complaint text below"
)

complaint = st.text_area(
    "Complaint"
)

if st.button("Analyze Complaint"):

    if complaint.strip() == "":
        st.warning("Please enter complaint")

    else:

        # Officer Prediction
        officer = routing_model.predict(
            [complaint]
        )[0]

        # Priority Prediction
        priority = priority_model.predict(
            [complaint]
        )[0]

        # ETA Prediction
        vector = vectorizer.transform(
            [complaint]
        )

        eta = eta_model.predict(
            vector
        )[0]

        # Similarity Search
        query_embedding = embedding_model.encode(
            [complaint]
        )

        distances, indices = index.search(
            np.array(query_embedding),
            3
        )

        # Results
        st.subheader("Prediction Results")

        st.success(
            f"Assigned Officer: {officer}"
        )

        st.info(
            f"Priority: {priority}"
        )

        st.warning(
            f"Estimated Resolution Days: {round(eta)}"
        )

        st.subheader("Similar Complaints")

        for idx in indices[0]:

            st.write(
                "-",
                df.iloc[idx]["complaint_text"]
            )