import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split

# Create directories
os.makedirs("data/processed", exist_ok=True)

# -----------------------------
# Load datasets
# -----------------------------

ratings = pd.read_csv(
    "data/raw/ratings.dat",
    sep="::",
    engine="python",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

movies = pd.read_csv(
    "data/raw/movies.dat",
    sep="::",
    engine="python",
    encoding="latin-1",
    names=["movie_id", "title", "genres"]
)

users = pd.read_csv(
    "data/raw/users.dat",
    sep="::",
    engine="python",
    names=["user_id", "gender", "age", "occupation", "zip"]
)

print("Ratings Shape:", ratings.shape)
print("Movies Shape:", movies.shape)
print("Users Shape:", users.shape)

# -----------------------------
# Create user mapping
# -----------------------------

unique_users = ratings["user_id"].unique()
user_map = {
    int(raw_id): int(idx)
    for idx, raw_id in enumerate(unique_users)
}

# -----------------------------
# Create movie mapping
# -----------------------------

unique_movies = ratings["movie_id"].unique()
item_map = {
    int(raw_id): int(idx)
    for idx, raw_id in enumerate(unique_movies)
}

# Save mappings
with open("data/processed/user_map.json", "w") as f:
    json.dump(user_map, f)

with open("data/processed/item_map.json", "w") as f:
    json.dump(item_map, f)

print("Mappings saved!")

# -----------------------------
# Apply mappings
# -----------------------------

ratings["user_id"] = ratings["user_id"].map(user_map)
ratings["movie_id"] = ratings["movie_id"].map(item_map)

# -----------------------------
# Train-Test Split
# -----------------------------

train_data = []
test_data = []

# Leave-One-Out split
for user in ratings["user_id"].unique():

    user_ratings = ratings[ratings["user_id"] == user]

    # sort by timestamp
    user_ratings = user_ratings.sort_values("timestamp")

    # last interaction -> test
    test_row = user_ratings.iloc[-1]

    # remaining -> train
    train_rows = user_ratings.iloc[:-1]

    train_data.append(train_rows)
    test_data.append(test_row)

train_df = pd.concat(train_data)
test_df = pd.DataFrame(test_data)

# -----------------------------
# Save processed files
# -----------------------------

train_df.to_csv(
    "data/processed/train.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test.csv",
    index=False
)

print("Train/Test files saved!")

print("\nTrain Shape:", train_df.shape)
print("Test Shape:", test_df.shape)

print("\nDAY 1 COMPLETED SUCCESSFULLY")