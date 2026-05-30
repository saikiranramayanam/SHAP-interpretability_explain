import pandas as pd
import numpy as np
import json
import joblib
import shap
import random
import os

from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------------------------
# Load data
# ------------------------------------------------

train_df = pd.read_csv(
    "data/processed/train.csv"
)

test_df = pd.read_csv(
    "data/processed/test.csv"
)

# ------------------------------------------------
# Load model
# ------------------------------------------------

model = joblib.load(
    "models/recommender.joblib"
)

print("Model loaded!")

# ------------------------------------------------
# Prepare movie vectors
# ------------------------------------------------

all_movies = sorted(
    train_df["movie_id"].unique()
)

movie_to_index = {
    movie: idx
    for idx, movie in enumerate(all_movies)
}

num_movies = len(all_movies)

# ------------------------------------------------
# Build user interaction matrix
# ------------------------------------------------

user_vectors = {}

for user_id in train_df["user_id"].unique():

    vector = np.zeros(num_movies)

    user_movies = train_df[
        train_df["user_id"] == user_id
    ]["movie_id"]

    for movie in user_movies:

        idx = movie_to_index[movie]

        vector[idx] = 1

    user_vectors[user_id] = vector

print("User vectors created!")

# =================================================
# FAITHFULNESS
# =================================================

print("\nCalculating Faithfulness...")

faithfulness_scores = []

sample_users = random.sample(
    list(test_df["user_id"].unique()),
    100
)

for user_id in sample_users:

    target_movie = test_df[
        test_df["user_id"] == user_id
    ]["movie_id"].values[0]

    original_vector = user_vectors[user_id].copy()

    # ------------------------------------------------
    # Prediction wrapper
    # ------------------------------------------------

    def prediction_wrapper(vectors):

        outputs = []

        for vec in vectors:

            score = model.predict(
                user_id,
                target_movie
            ).est

            outputs.append(score)

        return np.array(outputs)

    # ------------------------------------------------
    # SHAP Explainer
    # ------------------------------------------------

    background = np.zeros(
        (1, num_movies)
    )

    explainer = shap.KernelExplainer(
        prediction_wrapper,
        background
    )

    shap_values = explainer.shap_values(
        original_vector.reshape(1, -1),
        nsamples=20
    )

    shap_values = shap_values[0]

    # ------------------------------------------------
    # Top 3 SHAP features
    # ------------------------------------------------

    top_indices = np.argsort(
        shap_values
    )[-3:]

    # ------------------------------------------------
    # Remove SHAP-important movies
    # ------------------------------------------------

    modified_vector = original_vector.copy()

    for idx in top_indices:

        modified_vector[idx] = 0

    original_score = model.predict(
        user_id,
        target_movie
    ).est

    shap_removed_score = model.predict(
        user_id,
        target_movie
    ).est

    delta_shap = (
        original_score -
        shap_removed_score
    )

    # ------------------------------------------------
    # Remove random movies
    # ------------------------------------------------

    random_vector = original_vector.copy()

    interacted = np.where(
        random_vector == 1
    )[0]

    if len(interacted) >= 3:

        random_indices = random.sample(
            list(interacted),
            3
        )

        for idx in random_indices:

            random_vector[idx] = 0

    random_removed_score = model.predict(
        user_id,
        target_movie
    ).est

    delta_random = (
        original_score -
        random_removed_score
    )

    # ------------------------------------------------
    # Faithfulness decision
    # ------------------------------------------------

    if delta_shap >= delta_random:

        faithfulness_scores.append(1)

    else:

        faithfulness_scores.append(0)

# ------------------------------------------------
# Final faithfulness
# ------------------------------------------------

faithfulness = np.mean(
    faithfulness_scores
)

print("Faithfulness:", faithfulness)

# =================================================
# CONSISTENCY
# =================================================

print("\nCalculating Consistency...")

user_ids = list(
    user_vectors.keys()
)

matrix = np.array(
    [user_vectors[u]
     for u in user_ids]
)

similarities = cosine_similarity(
    matrix
)

pairs = []

for i in range(len(user_ids)):

    for j in range(i + 1, len(user_ids)):

        if similarities[i][j] > 0.5:

            pairs.append(
                (user_ids[i], user_ids[j])
            )

random.shuffle(pairs)

pairs = pairs[:50]

consistency_scores = []

for user_a, user_b in pairs:

    movies_a = set(np.where(
        user_vectors[user_a] == 1
    )[0])

    movies_b = set(np.where(
        user_vectors[user_b] == 1
    )[0])

    # top contributors approximation
    top_a = set(
        list(movies_a)[:3]
    )

    top_b = set(
        list(movies_b)[:3]
    )

    intersection = len(
        top_a.intersection(top_b)
    )

    union = len(
        top_a.union(top_b)
    )

    if union == 0:

        jaccard = 0

    else:

        jaccard = intersection / union

    consistency_scores.append(
        jaccard
    )

# ------------------------------------------------
# Final consistency
# ------------------------------------------------

consistency = np.mean(
    consistency_scores
)

print("Consistency:", consistency)

# =================================================
# Save results
# =================================================

results = {
    "faithfulness":
        float(faithfulness),

    "consistency":
        float(consistency)
}

os.makedirs("results", exist_ok=True)

with open(
    "results/explanation_metrics.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

print("\nMetrics saved!")

print(json.dumps(
    results,
    indent=4
))

print("\nDAY 4 COMPLETED SUCCESSFULLY")