import os

import httpx
from dotenv import load_dotenv

load_dotenv()


class TMDBClient:

    def __init__(self):
        self.base_url = os.getenv("TMDB_BASE_URL")
        self.access_token = os.getenv("TMDB_ACCESS_TOKEN")

        if not self.access_token:
            raise ValueError("TMDB_ACCESS_TOKEN is missing")

        self.client = httpx.Client(
            base_url=self.base_url,  # type: ignore
            headers={
                "Authorization": f"Bearer {self.access_token}",
                "accept": "application/json",
            },
            timeout=20.0,
        )

    def search_movie(self, title: str):
        response = self.client.get(
            "/search/movie",
            params={
                "query": title,
                "include_adult": False,
                "language": "en-US",
            },
        )

        response.raise_for_status()

        return response.json()["results"]

    def get_movie_details(self, movie_id: int):
        response = self.client.get(
            f"/movie/{movie_id}",
            params={
                "append_to_response": "credits,keywords",
                "language": "en-US",
            },
        )

        response.raise_for_status()

        return response.json()

    def close(self):
        self.client.close()
