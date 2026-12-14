import pandas as pd

DATA_DIR = "data/ml-latest-small"

movies = pd.read_csv(f"{DATA_DIR}/movies.csv")
ratings = pd.read_csv(f"{DATA_DIR}/ratings.csv")
tags = pd.read_csv(f"{DATA_DIR}/tags.csv")

print("\n========== DATASET OVERVIEW ==========")

print(f"Movies:  {len(movies)}")
print(f"Ratings: {len(ratings)}")
print(f"Tags:    {len(tags)}")

print("\n========== MOVIES ==========")
print(movies.head(5).to_string(index=False))

print("\n========== RATINGS ==========")
print(ratings.head(5).to_string(index=False))

print("\n========== TAGS ==========")
print(tags.head(5).to_string(index=False))

print("\n========== TOP GENRES ==========")

genres = movies["genres"].str.split("|").explode()

print(genres.value_counts().head(15))
