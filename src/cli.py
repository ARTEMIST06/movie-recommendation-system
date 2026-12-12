"""Command-line interface for the movie recommender.

Examples
--------
    python -m src.cli list
    python -m src.cli recommend "Inception" --top 5
    python -m src.cli recommend "incept"          # unique substring works
    python -m src.cli search animation
    python -m src.cli preferences "space adventure survival" --top 5
    python -m src.cli similar "Inception" "The Matrix"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/cli.py ...`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.recommender import MovieRecommender, Recommendation, load_movies
else:
    from .recommender import MovieRecommender, Recommendation, load_movies

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "movies.csv"


def format_recommendations(recs: list[Recommendation]) -> str:
    if not recs:
        return "No similar movies found in the catalogue."
    lines = []
    for rank, rec in enumerate(recs, start=1):
        movie = rec.movie
        lines.append(
            f"{rank}. {movie.title} ({movie.year}) — similarity {rec.score:.3f} "
            f"| {', '.join(movie.genres)} | rating {movie.rating:.1f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="movie-recommender",
        description="Content-based movie recommendations (TF-IDF + cosine similarity).",
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to movies CSV")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List every movie in the catalogue")

    p_rec = sub.add_parser("recommend", help="Recommend movies similar to a title")
    p_rec.add_argument("title", help="Movie title (unique substring is enough)")
    p_rec.add_argument("--top", type=int, default=5, help="How many to show (default 5)")

    p_search = sub.add_parser("search", help="Search titles, genres and keywords")
    p_search.add_argument("query")

    p_pref = sub.add_parser("preferences", help="Recommend from free-text preferences")
    p_pref.add_argument("text", help='e.g. "space adventure robots"')
    p_pref.add_argument("--top", type=int, default=5)

    p_sim = sub.add_parser("similar", help="Cosine similarity between two movies")
    p_sim.add_argument("title_a")
    p_sim.add_argument("title_b")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        recommender = MovieRecommender(load_movies(args.data))
        if args.command == "list":
            for movie in sorted(recommender.movies, key=lambda m: m.title):
                print(f"{movie.title} ({movie.year}) — {', '.join(movie.genres)}")
        elif args.command == "recommend":
            print(f"Because you watched '{args.title}':")
            print(format_recommendations(recommender.recommend(args.title, top_n=args.top)))
        elif args.command == "search":
            results = recommender.search(args.query)
            if not results:
                print(f"No movies match '{args.query}'.")
            for movie in results:
                print(f"{movie.title} ({movie.year}) — {', '.join(movie.genres)}")
        elif args.command == "preferences":
            print(f"Top matches for '{args.text}':")
            print(format_recommendations(
                recommender.recommend_for_preferences(args.text, top_n=args.top)
            ))
        elif args.command == "similar":
            score = recommender.similarity(args.title_a, args.title_b)
            print(f"Similarity between '{args.title_a}' and '{args.title_b}': {score:.3f}")
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
