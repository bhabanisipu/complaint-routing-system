import pandas as pd
import numpy as np
import joblib
import faiss

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error
)

from sentence_transformers import SentenceTransformer

# Load dataset
df = pd.read_csv("../data/complaints.csv")

print("Dataset Loaded")

# =====================================
# Officer Routing Model
# =====================================

X = df["complaint_text"]
y = df["officer"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

routing_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression())
])

routing_model.fit(
    X_train,
    y_train
)

y_pred = routing_model.predict(
    X_test
)

print("\nOfficer Routing Accuracy:")

print(
    accuracy_score(
        y_test,
        y_pred
    )
)

joblib.dump(
    routing_model,
    "../models/routing_model.pkl"
)

# =====================================
# Priority Prediction
# =====================================

X = df["complaint_text"]
y = df["priority"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

priority_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression())
])

priority_model.fit(
    X_train,
    y_train
)

y_pred = priority_model.predict(
    X_test
)

print("\nPriority Accuracy:")

print(
    accuracy_score(
        y_test,
        y_pred
    )
)

joblib.dump(
    priority_model,
    "../models/priority_model.pkl"
)

# =====================================
# ETA Prediction
# =====================================

X = df["complaint_text"]
y = df["eta_days"]

vectorizer = TfidfVectorizer()

X_vectors = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectors,
    y,
    test_size=0.2,
    random_state=42
)

eta_model = RandomForestRegressor()

eta_model.fit(
    X_train,
    y_train
)

y_pred = eta_model.predict(
    X_test
)

print("\nETA MAE:")

print(
    mean_absolute_error(
        y_test,
        y_pred
    )
)

joblib.dump(
    eta_model,
    "../models/eta_model.pkl"
)

joblib.dump(
    vectorizer,
    "../models/vectorizer.pkl"
)

# =====================================
# Similarity Search
# =====================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

texts = df["complaint_text"].tolist()

embeddings = embedding_model.encode(
    texts
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(
    np.array(embeddings)
)

faiss.write_index(
    index,
    "../models/vector_index.faiss"
)

print("\nAll Models Saved")