import pandas as pd


def load_movie_data(data_dir: str) -> pd.DataFrame:
    movies = pd.read_csv(f"{data_dir}/movies.csv")
    tags = pd.read_csv(f"{data_dir}/tags.csv")

    # Collect all user tags associated with each movie.
    movie_tags = (
        tags.groupby("movieId")["tag"]
        .apply(lambda values: " ".join(values.astype(str)))
        .reset_index()
    )

    # Attach tags to movie metadata.
    movies = movies.merge(
        movie_tags,
        on="movieId",
        how="left",
    )

    movies["tag"] = movies["tag"].fillna("")

    # Combine movie genres and tags into one text document.
    movies["features"] = (
        movies["genres"].str.replace("|", " ", regex=False) + " " + movies["tag"]
    )

    return movies
