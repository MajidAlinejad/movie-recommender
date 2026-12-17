import argparse
import json
import logging
import time

from pathlib import Path

import httpx
import pandas as pd

from app.data.tmdb_client import TMDBClient

ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "data" / "ml-latest-small"
CACHE_DIR = ROOT / "data" / "cache" / "tmdb"
OUTPUT_FILE = ROOT / "data" / "processed" / "movies_enriched.parquet"

CHECKPOINT_SIZE = 25
REQUEST_DELAY = 0.25

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger(__name__)


def load_movielens_data():
    movies = pd.read_csv(SOURCE_DIR / "movies.csv")
    links = pd.read_csv(SOURCE_DIR / "links.csv")
    ratings = pd.read_csv(SOURCE_DIR / "ratings.csv")
    tags = pd.read_csv(SOURCE_DIR / "tags.csv")

    # Aggregate user ratings per movie.
    rating_stats = (
        ratings.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "movielens_rating",
                "count": "rating_count",
            }
        )
    )

    # Collect unique tags per movie.
    movie_tags = (
        tags.groupby("movieId")["tag"]
        .apply(lambda values: sorted(set(values.dropna().astype(str))))
        .reset_index(name="tags")
    )

    # Combine all MovieLens information.
    movies = movies.merge(links, on="movieId", how="left")
    movies = movies.merge(rating_stats, on="movieId", how="left")
    movies = movies.merge(movie_tags, on="movieId", how="left")

    movies["tags"] = movies["tags"].apply(
        lambda value: value if isinstance(value, list) else []
    )

    movies["tmdbId"] = pd.to_numeric(movies["tmdbId"], errors="coerce")

    return movies


def fetch_details(tmdb, movie_id):
    """Fetch TMDB metadata with basic retry handling."""

    for attempt in range(4):
        try:
            return tmdb.get_movie_details(movie_id)

        except httpx.HTTPStatusError as error:
            status = error.response.status_code

            if status == 404:
                logger.warning("TMDB movie not found: %s", movie_id)
                return None

            if status == 429 or status >= 500:
                retry_after = error.response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else 2**attempt

                logger.warning(
                    "TMDB returned %s. Retrying in %s seconds.",
                    status,
                    delay,
                )
                time.sleep(delay)
                continue

            raise

        except httpx.RequestError:
            if attempt == 3:
                raise

            time.sleep(2**attempt)

    return None


def normalize_movie(movie, details):
    credits = details.get("credits", {})

    directors = [
        person["name"]
        for person in credits.get("crew", [])
        if person.get("job") == "Director"
    ]

    cast = [person["name"] for person in credits.get("cast", [])[:10]]

    keywords = [
        keyword["name"] for keyword in details.get("keywords", {}).get("keywords", [])
    ]

    collection = details.get("belongs_to_collection")

    return {
        "movieId": int(movie["movieId"]),
        "tmdbId": int(details["id"]),
        "title": movie["title"],
        "tmdb_title": details.get("title"),
        "overview": details.get("overview", ""),
        "genres": movie["genres"],
        "tmdb_genres": [genre["name"] for genre in details.get("genres", [])],
        "directors": directors,
        "cast": cast,
        "keywords": keywords,
        "tags": movie["tags"],
        "collection": (collection["name"] if collection else None),
        "tmdb_rating": details.get("vote_average"),
        "tmdb_vote_count": details.get("vote_count"),
        "popularity": details.get("popularity"),
        "runtime": details.get("runtime"),
        "release_date": details.get("release_date"),
        "poster_path": details.get("poster_path"),
        "movielens_rating": movie["movielens_rating"],
        "rating_count": (
            int(movie["rating_count"]) if pd.notna(movie["rating_count"]) else 0
        ),
    }


def save_dataset(records):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(records)

    dataframe.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    logger.info(
        "Saved %s enriched movies to %s",
        len(dataframe),
        OUTPUT_FILE,
    )


def run(limit=None):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    movies = load_movielens_data()

    # Only movies with valid TMDB IDs.
    movies = movies.dropna(subset=["tmdbId"]).copy()

    movies["tmdbId"] = movies["tmdbId"].astype(int)

    if limit:
        movies = movies.head(limit)

    logger.info("Movies to process: %s", len(movies))

    tmdb = TMDBClient()

    records = []

    try:
        for position, (_, movie) in enumerate(movies.iterrows(), start=1):
            tmdb_id = int(movie["tmdbId"])

            cache_file = CACHE_DIR / f"{tmdb_id}.json"

            # Reuse cached metadata.
            if cache_file.exists():
                with cache_file.open() as file:
                    details = json.load(file)

            else:
                details = fetch_details(tmdb, tmdb_id)

                if details is None:
                    continue

                # Save raw TMDB response.
                with cache_file.open("w") as file:
                    json.dump(details, file, ensure_ascii=False)

                time.sleep(REQUEST_DELAY)

            record = normalize_movie(movie, details)
            records.append(record)

            if position % CHECKPOINT_SIZE == 0:
                save_dataset(records)

            logger.info(
                "[%s/%s] Processed: %s",
                position,
                len(movies),
                movie["title"],
            )

    finally:
        tmdb.close()

        if records:
            save_dataset(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of movies to process. 0 means all.",
    )

    args = parser.parse_args()

    run(limit=args.limit or None)
