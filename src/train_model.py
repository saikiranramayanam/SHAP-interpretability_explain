import pandas as pd
import numpy as np
import json
import os
import joblib

from surprise import Dataset
from surprise import Reader
from surprise import SVD

from sklearn.metrics import ndcg_score
from collections import defaultdict

# Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ------------------------------------------------
# Load processed data
# ------------------------------------------------

train_df = pd.read_csv("data/processed/train.csv")
test_df = pd.read_csv("data/processed/test.csv")

print("Train Shape:", train_df.shape)
print("Test Shape:", test_df.shape)

# ------------------------------------------------
# BASELINE MODEL
# Popularity Recommender
# ------------------------------------------------

movie_popularity = (
    train_df.groupby("movie_id")
    .size()
    .sort_values(ascending=False)
)

top_10_popular = movie_popularity.head(10).index.tolist()

# ------------------------------------------------
# Precision@10 for baseline
# ------------------------------------------------

baseline_hits = 0
total_users = len(test_df)

for _, row in test_df.iterrows():

    true_movie = row["movie_id"]

    if true_movie in top_10_popular:
        baseline_hits += 1

baseline_precision = baseline_hits / total_users

# ------------------------------------------------
# Baseline NDCG@10
# ------------------------------------------------

baseline_ndcg_scores = []

for _, row in test_df.iterrows():

    true_movie = row["movie_id"]

    relevance = [1 if movie == true_movie else 0
                 for movie in top_10_popular]

    score = ndcg_score([relevance], [list(range(10, 0, -1))])

    baseline_ndcg_scores.append(score)

baseline_ndcg = np.mean(baseline_ndcg_scores)

# ------------------------------------------------
# Save baseline metrics
# ------------------------------------------------

baseline_metrics = {
    "precision_at_10": float(baseline_precision),
    "ndcg_at_10": float(baseline_ndcg)
}

with open("results/baseline_metrics.json", "w") as f:
    json.dump(baseline_metrics, f, indent=4)

print("\nBaseline Metrics:")
print(baseline_metrics)

# ------------------------------------------------
# SVD MODEL
# ------------------------------------------------

reader = Reader(rating_scale=(1, 5))

data = Dataset.load_from_df(
    train_df[["user_id", "movie_id", "rating"]],
    reader
)

trainset = data.build_full_trainset()

model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.005,
    reg_all=0.02,
    random_state=42
)

print("\nTraining SVD Model...")
model.fit(trainset)

# ------------------------------------------------
# Save model
# ------------------------------------------------

joblib.dump(model, "models/recommender.joblib")

print("\nModel saved!")

# ------------------------------------------------
# Generate recommendations
# ------------------------------------------------

all_movies = train_df["movie_id"].unique()

user_seen_movies = (
    train_df.groupby("user_id")["movie_id"]
    .apply(set)
    .to_dict()
)

# ------------------------------------------------
# Precision@10 and NDCG@10
# ------------------------------------------------

svd_hits = 0
svd_ndcg_scores = []

for _, row in test_df.iterrows():

    user_id = row["user_id"]
    true_movie = row["movie_id"]

    seen_movies = user_seen_movies.get(user_id, set())

    unseen_movies = [
        movie for movie in all_movies
        if movie not in seen_movies
    ]

    predictions = []

    for movie in unseen_movies:

        pred = model.predict(user_id, movie)

        predictions.append(
            (movie, pred.est)
        )

    predictions.sort(
        key=lambda x: x[1],
        reverse=True
    )

    top_10 = predictions[:10]

    recommended_movies = [
        movie for movie, score in top_10
    ]

    # Precision@10
    if true_movie in recommended_movies:
        svd_hits += 1

    # NDCG@10
    relevance = [
        1 if movie == true_movie else 0
        for movie in recommended_movies
    ]

    scores = list(range(10, 0, -1))

    ndcg = ndcg_score([relevance], [scores])

    svd_ndcg_scores.append(ndcg)

# ------------------------------------------------
# Final Metrics
# ------------------------------------------------

svd_precision = svd_hits / total_users
svd_ndcg = np.mean(svd_ndcg_scores)

model_metrics = {
    "precision_at_10": float(svd_precision),
    "ndcg_at_10": float(svd_ndcg)
}

# ------------------------------------------------
# Save metrics
# ------------------------------------------------

with open("results/model_metrics.json", "w") as f:
    json.dump(model_metrics, f, indent=4)

print("\nSVD Metrics:")
print(model_metrics)

print("\nDAY 2 COMPLETED SUCCESSFULLY")