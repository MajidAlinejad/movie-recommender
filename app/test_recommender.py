from app.recommender.engine import MovieRecommender

DATA_PATH = "data/processed/movies_enriched.parquet"

recommender = MovieRecommender(DATA_PATH)
results = recommender.recommend(
    liked_movies=[
        # "Inception (2010)",
        # "Interstellar (2014)",
        # "Matrix, The (1999)",
        "Toy Story (1995)",
        "Jumanji (1995)",
        "Mortal Kombat (1995)",
    ],
    limit=10,
)

for index, movie in enumerate(results, start=1):
    print(f"\n{index}. {movie['title']}")
    print(f"   Genres: {movie['genres']}")
    print(f"   Directors: {movie['directors']}")
    print(f"   Similarity: {movie['similarity_score']}")
