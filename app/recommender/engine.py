import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURE_WEIGHTS = {
    "directors": 0.25,
    "genres": 0.20,
    "keywords": 0.20,
    "overview": 0.20,
    "cast": 0.10,
    "collection": 0.05,
}


def normalize_title(title: str) -> str:
    """Normalize titles so 'Matrix, The' matches 'The Matrix'."""
    title = re.sub(r"\s*\(\d{4}\)$", "", title.strip().lower())

    match = re.match(r"^(.*),\s*(the|a|an)$", title)
    if match:
        title = f"{match.group(2)} {match.group(1)}"

    return re.sub(r"[^a-z0-9]+", " ", title).strip()


def to_text(value) -> str:
    """Convert scalar and iterable metadata into searchable text."""

    if value is None:
        return ""

    # Handle lists, tuples, sets, NumPy arrays, etc.
    if not pd.api.types.is_scalar(value):
        return " ".join(text for item in value if (text := to_text(item)))

    # Handle scalar missing values.
    if pd.isna(value):
        return ""

    return str(value).replace("|", " ")


class MovieRecommender:
    def __init__(self, data_path: str):
        self.movies = pd.read_parquet(data_path)

        self.vectorizers = {}
        self.feature_matrices = {}
        self.active_weights = {}

        for feature, weight in FEATURE_WEIGHTS.items():
            documents = self.movies[feature].apply(to_text)

            try:
                vectorizer = TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )

                matrix = vectorizer.fit_transform(documents)

                self.vectorizers[feature] = vectorizer
                self.feature_matrices[feature] = matrix
                self.active_weights[feature] = weight

            except ValueError:
                # Skip features with no usable vocabulary.
                continue

        if not self.feature_matrices:
            raise ValueError("No usable movie features found.")

        self.title_to_index = {}

        for index, title in enumerate(self.movies["title"]):
            normalized = normalize_title(title)
            self.title_to_index.setdefault(normalized, index)

        # Renormalize weights if any feature was skipped.
        total_weight = sum(self.active_weights.values())

        self.active_weights = {
            feature: weight / total_weight
            for feature, weight in self.active_weights.items()
        }

    def recommend(self, liked_movies: list[str], limit: int = 5):
        movie_indices = []

        for title in liked_movies:
            normalized = normalize_title(title)
            index = self.title_to_index.get(normalized)

            if index is None:
                raise ValueError(f"Movie not found: {title}")

            movie_indices.append(index)

        if not movie_indices:
            raise ValueError("Provide at least one liked movie.")

        # Combine similarity scores from independent feature spaces.
        final_scores = None

        for feature, matrix in self.feature_matrices.items():
            scores = cosine_similarity(
                matrix[movie_indices],
                matrix,
            ).mean(axis=0)

            weighted_scores = scores * self.active_weights[feature]

            if final_scores is None:
                final_scores = weighted_scores
            else:
                final_scores += weighted_scores

        # Never recommend a movie the user already likes.
        final_scores[movie_indices] = -1  # type: ignore

        assert final_scores is not None
        ranked_indices = final_scores.argsort()[::-1][:limit]

        recommendations = []

        for index in ranked_indices:
            movie = self.movies.iloc[index]

            recommendations.append(
                {
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "directors": movie["directors"],
                    "similarity_score": round(float(final_scores[index]), 4),
                }
            )

        return recommendations
