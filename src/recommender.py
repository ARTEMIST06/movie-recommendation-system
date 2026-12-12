"""Content-based movie recommender using TF-IDF + cosine similarity.

Implemented from scratch with the Python standard library only — no
scikit-learn, no numpy — so it runs anywhere Python 3.9+ runs, and so the
maths stays visible instead of hidden behind a library call.

How it works
------------
1. Each movie becomes a text document: genres (weighted x3), keywords
   (weighted x2) and a short overview written for this project.
2. Documents are tokenised, stop-words removed, and converted to TF-IDF
   vectors:  tf = 1 + log(count),  idf = log((1 + N) / (1 + df)) + 1.
3. Vectors are L2-normalised, so cosine similarity is a plain dot product.
4. `recommend(title)` ranks every other movie by similarity to that movie.
   `recommend_for_preferences(text)` builds a query vector from free text
   (e.g. "space adventure robots") and ranks against the same index.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "as", "at", "by", "from", "is", "are", "was", "were", "be", "been",
    "his", "her", "their", "he", "she", "they", "it", "its", "who",
    "when", "after", "before", "into", "one", "two", "new", "must",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stop-words and 1-char tokens."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOP_WORDS]


@dataclass
class Movie:
    title: str
    year: int
    genres: list[str]
    keywords: list[str]
    overview: str
    rating: float = 0.0

    def document(self) -> str:
        """Weighted text representation: genres matter most, then keywords."""
        genre_text = " ".join(g.replace("-", " ") for g in self.genres)
        keyword_text = " ".join(k.replace("-", " ") for k in self.keywords)
        return f"{genre_text} {genre_text} {genre_text} {keyword_text} {keyword_text} {self.overview}"


@dataclass
class Recommendation:
    movie: Movie
    score: float  # cosine similarity in [0, 1]


@dataclass
class MovieRecommender:
    movies: list[Movie]
    _idf: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _vectors: list[dict[str, float]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.movies:
            raise ValueError("MovieRecommender needs at least one movie")
        self._build_index()

    # ----- index construction -------------------------------------------------

    def _build_index(self) -> None:
        docs = [tokenize(m.document()) for m in self.movies]
        n = len(docs)
        doc_freq: Counter[str] = Counter()
        for tokens in docs:
            doc_freq.update(set(tokens))
        # Smoothed idf (same form scikit-learn uses by default).
        self._idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0 for term, df in doc_freq.items()
        }
        self._vectors = [self._vectorize(tokens) for tokens in docs]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(t for t in tokens if t in self._idf)
        vector = {
            term: (1.0 + math.log(count)) * self._idf[term]
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    # ----- similarity -----------------------------------------------------------

    @staticmethod
    def cosine(a: dict[str, float], b: dict[str, float]) -> float:
        """Dot product of two L2-normalised sparse vectors."""
        if len(a) > len(b):
            a, b = b, a
        return sum(value * b.get(term, 0.0) for term, value in a.items())

    def similarity(self, title_a: str, title_b: str) -> float:
        i, j = self._find_index(title_a), self._find_index(title_b)
        return self.cosine(self._vectors[i], self._vectors[j])

    # ----- lookup -----------------------------------------------------------------

    def _find_index(self, title: str) -> int:
        """Exact (case-insensitive) match first, then unique substring match."""
        wanted = title.strip().lower()
        for i, movie in enumerate(self.movies):
            if movie.title.lower() == wanted:
                return i
        matches = [i for i, m in enumerate(self.movies) if wanted in m.title.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(self.movies[i].title for i in matches)
            raise ValueError(f"'{title}' matches several movies: {names}. Be more specific.")
        raise ValueError(f"Movie not found: '{title}'. Use the `list` command to see titles.")

    def search(self, query: str) -> list[Movie]:
        q = query.strip().lower()
        return [
            m for m in self.movies
            if q in m.title.lower()
            or q in " ".join(m.genres).lower()
            or q in " ".join(m.keywords).lower()
        ]

    # ----- recommendations -----------------------------------------------------------

    def recommend(self, title: str, top_n: int = 5) -> list[Recommendation]:
        """Movies most similar to `title` (the movie itself is excluded)."""
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        index = self._find_index(title)
        return self._rank(self._vectors[index], top_n, exclude={index})

    def recommend_for_preferences(self, text: str, top_n: int = 5) -> list[Recommendation]:
        """Rank movies against free-text preferences, e.g. 'heist crime thriller'."""
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        vector = self._vectorize(tokenize(text))
        if not vector:
            raise ValueError(
                "None of those words appear in the catalogue. "
                "Try genre/keyword words like 'space', 'heist' or 'animation'."
            )
        return self._rank(vector, top_n, exclude=set())

    def _rank(self, query_vector: dict[str, float], top_n: int, exclude: set[int]) -> list[Recommendation]:
        scored = [
            Recommendation(movie, self.cosine(query_vector, self._vectors[i]))
            for i, movie in enumerate(self.movies)
            if i not in exclude
        ]
        # Similarity first; rating breaks ties so equal matches surface better films.
        scored.sort(key=lambda r: (r.score, r.movie.rating), reverse=True)
        return [r for r in scored if r.score > 0][:top_n]


def load_movies(csv_path: str | Path) -> list[Movie]:
    """Load the catalogue CSV: title,year,genres,keywords,overview,rating.

    Genres and keywords are pipe-separated inside their column
    (e.g. ``Action|Sci-Fi``) so commas stay free for the overview text.
    """
    movies: list[Movie] = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            movies.append(
                Movie(
                    title=row["title"].strip(),
                    year=int(row["year"]),
                    genres=[g.strip() for g in row["genres"].split("|") if g.strip()],
                    keywords=[k.strip() for k in row["keywords"].split("|") if k.strip()],
                    overview=row["overview"].strip(),
                    rating=float(row.get("rating") or 0),
                )
            )
    if not movies:
        raise ValueError(f"No movies found in {csv_path}")
    return movies
