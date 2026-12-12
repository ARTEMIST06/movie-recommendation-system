# Movie Recommendation System

A content-based movie recommender in pure Python: TF-IDF vectors built from
each movie's genres, keywords and overview, ranked by cosine similarity.
Implemented **from scratch with the standard library only** — no
scikit-learn, no numpy, nothing to install — so the maths is fully visible in
the code.

Includes a sample catalogue of 40 well-known movies (`data/movies.csv`) with
short overviews written for this project, and a command-line interface.

## Features

- **Recommend by title** — "because you watched X", ranked by similarity score.
  Unique substrings work too (`recommend incept`); ambiguous ones ask you to
  be more specific.
- **Recommend by preference** — free text such as
  `"space adventure survival"` is turned into a TF-IDF query vector and ranked
  against the catalogue.
- **Search** the catalogue by title, genre or keyword.
- **Similarity score** between any two movies (cosine, 0–1).
- **Weighted fields** — genres count ×3 and keywords ×2 relative to overview
  words, so genre matches dominate sensibly.
- **Unit tests** covering tokenisation, ranking, lookup errors, preference
  queries and the shipped dataset.

## How it works

1. Each movie becomes a text document: genres (×3), keywords (×2), overview.
2. Text is tokenised (lowercase, stop-words removed).
3. TF-IDF vectors: `tf = 1 + log(count)`,
   `idf = log((1 + N) / (1 + df)) + 1` (the smoothed form scikit-learn uses).
4. Vectors are L2-normalised, so cosine similarity is a sparse dot product.
5. Recommendations are the highest-similarity movies; rating breaks ties.

## Tech stack

- Python 3.9+ (standard library only: `csv`, `math`, `re`, `argparse`,
  `dataclasses`, `unittest`)
- CSV dataset — swap in your own file with the same columns

## Setup / run

No dependencies to install. Clone and run from the project root:

```bash
git clone https://github.com/ARTEMIST06/movie-recommendation-system.git
cd movie-recommendation-system

python3 -m src.cli list
python3 -m src.cli recommend "Inception" --top 5
python3 -m src.cli recommend "Toy Story"
python3 -m src.cli search animation
python3 -m src.cli preferences "space adventure survival" --top 5
python3 -m src.cli similar "Inception" "The Matrix"
```

Use your own catalogue with `--data path/to/movies.csv`. The CSV format is:

```csv
title,year,genres,keywords,overview,rating
Inception,2010,Sci-Fi|Action|Thriller,dream|heist,Short overview text,8.8
```

Genres and keywords are pipe-separated (`|`) so commas stay free for the
overview.

### Run the tests

```bash
python3 -m unittest discover -s tests -v
```

## Project structure

```
movie-recommendation-system/
├── data/
│   └── movies.csv            # Sample catalogue (40 movies)
├── src/
│   ├── __init__.py
│   ├── recommender.py        # TF-IDF index, cosine similarity, ranking
│   └── cli.py                # argparse CLI (list/recommend/search/…)
└── tests/
    └── test_recommender.py   # unittest suite
```

## Honest scope

- Content-based only: it recommends movies *similar in description* to one you
  liked. There is no user history, collaborative filtering or rating
  prediction, and no external movie API — the catalogue is the CSV you give it.
- The sample dataset is small (40 movies) and hand-written for learning;
  recommendation quality scales with catalogue size and metadata quality.
- Ratings in the CSV are approximate public scores used only as a tie-breaker.
