from app.data.tmdb_client import TMDBClient

tmdb = TMDBClient()

try:
    # Search for a movie.
    results = tmdb.search_movie("Inception")

    if not results:
        raise RuntimeError("Movie not found")

    movie = results[0]

    print("\n========== SEARCH RESULT ==========")
    print("Title:", movie["title"])
    print("TMDB ID:", movie["id"])
    print("Release:", movie["release_date"])

    # Fetch full metadata.
    details = tmdb.get_movie_details(movie["id"])

    print("\n========== MOVIE DETAILS ==========")
    print("Overview:", details["overview"])
    print("Genres:", [genre["name"] for genre in details["genres"]])

    print("TMDB Rating:", details["vote_average"])

    # Extract director.
    credits = details["credits"]

    directors = [
        person["name"] for person in credits["crew"] if person["job"] == "Director"
    ]

    print("Director:", directors)

    # Extract top 5 cast members.
    cast = [person["name"] for person in credits["cast"][:5]]

    print("Cast:", cast)

    # Extract keywords.
    keywords = [keyword["name"] for keyword in details["keywords"]["keywords"]]

    print("Keywords:", keywords)

    # Extract franchise information.
    collection = details.get("belongs_to_collection")

    print("Collection:", collection["name"] if collection else None)

finally:
    tmdb.close()
