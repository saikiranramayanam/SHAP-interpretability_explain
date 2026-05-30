import pandas as pd
import numpy as np
import json
import os
import joblib
import shap
import argparse

# ------------------------------------------------
# Command Line Arguments
# ------------------------------------------------

parser = argparse.ArgumentParser(
    description="Generate SHAP explanation for a recommendation"
)

parser.add_argument(
    "--user_id",
    type=int,
    required=True,
    help="User ID"
)

parser.add_argument(
    "--item_id",
    type=int,
    required=True,
    help="Target Item ID"
)

args = parser.parse_args()

USER_ID = args.user_id
TARGET_ITEM_ID = args.item_id

# ------------------------------------------------
# Load files
# ------------------------------------------------

train_df = pd.read_csv(
    "data/processed/train.csv"
)

movies = pd.read_csv(
    "data/raw/movies.dat",
    sep="::",
    engine="python",
    encoding="latin-1",
    names=["movie_id", "title", "genres"]
)

with open(
    "data/processed/item_map.json",
    "r"
) as f:

    item_map = json.load(f)

reverse_item_map = {
    int(v): int(k)
    for k, v in item_map.items()
}

# ------------------------------------------------
# Load model
# ------------------------------------------------

model = joblib.load(
    "models/recommender.joblib"
)

print("Model loaded!")

# ------------------------------------------------
# Create interaction vector
# ------------------------------------------------

all_movies = sorted(
    train_df["movie_id"].unique()
)

movie_to_index = {
    movie: idx
    for idx, movie in enumerate(all_movies)
}

num_movies = len(all_movies)

user_history = train_df[
    train_df["user_id"] == USER_ID
]

if len(user_history) == 0:
    raise ValueError(
        f"User {USER_ID} not found."
    )

user_vector = np.zeros(num_movies)

for movie in user_history["movie_id"]:

    if movie in movie_to_index:

        user_vector[
            movie_to_index[movie]
        ] = 1

print(
    "User watched movies:",
    int(user_vector.sum())
)

# ------------------------------------------------
# Prediction Wrapper
# ------------------------------------------------

def prediction_wrapper(user_vectors):

    predictions = []

    for vector in user_vectors:

        interacted_movies = np.where(
            vector == 1
        )[0]

        if len(interacted_movies) == 0:

            predictions.append(0)

            continue

        pred = model.predict(
            USER_ID,
            TARGET_ITEM_ID
        ).est

        predictions.append(pred)

    return np.array(predictions)

# ------------------------------------------------
# Background Dataset
# ------------------------------------------------

background = np.zeros(
    (1, num_movies)
)

# ------------------------------------------------
# SHAP Explainer
# ------------------------------------------------

print("\nCreating SHAP Explainer...")

explainer = shap.KernelExplainer(
    prediction_wrapper,
    background
)

# ------------------------------------------------
# Generate SHAP Values
# ------------------------------------------------

print("\nGenerating SHAP values...")

shap_values = explainer.shap_values(
    user_vector.reshape(1, -1),
    nsamples=50
)

if isinstance(shap_values, list):
    shap_values = shap_values[0]

shap_values = np.array(shap_values).flatten()

# ------------------------------------------------
# Top Contributors
# ------------------------------------------------

top_indices = np.argsort(
    shap_values
)[-5:][::-1]

top_contributors = []

for idx in top_indices:

    movie_internal_id = all_movies[idx]

    raw_movie_id = reverse_item_map.get(
        movie_internal_id,
        movie_internal_id
    )

    movie_row = movies[
        movies["movie_id"] == raw_movie_id
    ]

    if len(movie_row) > 0:

        movie_name = movie_row.iloc[0]["title"]

    else:

        movie_name = "Unknown"

    top_contributors.append({
        "item_id": int(raw_movie_id),
        "item_name": str(movie_name),
        "shap_value": float(
            shap_values[idx]
        )
    })

# ------------------------------------------------
# Recommendation Score
# ------------------------------------------------

recommendation_score = model.predict(
    USER_ID,
    TARGET_ITEM_ID
).est

# ------------------------------------------------
# Human Explanation
# ------------------------------------------------

movie_names = [
    c["item_name"]
    for c in top_contributors[:3]
]

if len(movie_names) >= 3:

    explanation_text = (
        f"We recommend this movie because "
        f"you enjoyed {movie_names[0]}, "
        f"{movie_names[1]}, and "
        f"{movie_names[2]}."
    )

else:

    explanation_text = (
        "This recommendation was generated "
        "based on your viewing history."
    )

# ------------------------------------------------
# Output JSON
# ------------------------------------------------

output = {
    "user_id": int(USER_ID),
    "item_id": int(TARGET_ITEM_ID),
    "recommendation_score": float(
        recommendation_score
    ),
    "top_contributors": top_contributors,
    "human_readable_explanation":
        explanation_text
}

# ------------------------------------------------
# Save
# ------------------------------------------------

os.makedirs(
    "results",
    exist_ok=True
)

with open(
    "results/explanation.json",
    "w"
) as f:

    json.dump(
        output,
        f,
        indent=4
    )

print("\nExplanation generated!")

print(
    json.dumps(
        output,
        indent=4
    )
)