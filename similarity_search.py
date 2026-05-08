import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

# Load dataset
df = pd.read_csv(
    "../data/complaints.csv"
)

# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Load FAISS index
index = faiss.read_index(
    "../models/vector_index.faiss"
)

def find_similar_complaints(
    query,
    top_k=3
):

    query_embedding = embedding_model.encode(
        [query]
    )

    distances, indices = index.search(
        np.array(query_embedding),
        top_k
    )

    results = []

    for idx in indices[0]:

        results.append(
            df.iloc[idx]["complaint_text"]
        )

    return results