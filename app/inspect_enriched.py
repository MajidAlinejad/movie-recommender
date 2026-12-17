import pandas as pd

path = "data/processed/movies_enriched.parquet"

movies = pd.read_parquet(path)

print("\n========== DATASET ==========")
print("Total movies:", len(movies))
print("Columns:", movies.columns.tolist())

print("\n========== INCEPTION ==========")

inception = movies[movies["title"].str.contains("Inception", case=False, na=False)]

for _, movie in inception.iterrows():
    print("\nTitle:", movie["title"])
    print("Director:", movie["directors"])
    print("Genres:", movie["tmdb_genres"])
    print("Cast:", movie["cast"])
    print("Keywords:", movie["keywords"])
    print("Collection:", movie["collection"])
    print("TMDB rating:", movie["tmdb_rating"])
    print("MovieLens rating:", movie["movielens_rating"])
    print("Overview:", movie["overview"])

print("\n========== DATA QUALITY ==========")

for column in [
    "directors",
    "cast",
    "keywords",
    "overview",
    "tmdb_rating",
]:
    missing = movies[column].isna().sum()
    print(f"{column}: {missing} missing")
