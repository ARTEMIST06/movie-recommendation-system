"""Tests for the TF-IDF recommender. Run: python -m unittest discover -s tests -v"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.recommender import Movie, MovieRecommender, load_movies, tokenize

DATA = Path(__file__).resolve().parent.parent / "data" / "movies.csv"


def small_catalogue() -> MovieRecommender:
    return MovieRecommender([
        Movie("Space Voyage", 2001, ["Sci-Fi"], ["space", "spaceship"],
              "A crew travels through space to a distant planet", 8.0),
        Movie("Star Journey", 2002, ["Sci-Fi"], ["space", "planet"],
              "Explorers journey through space searching for a new planet home", 7.5),
        Movie("Kitchen Romance", 2003, ["Romance"], ["cooking", "love"],
              "Two chefs fall in love while cooking in a small restaurant", 7.0),
        Movie("Haunted Manor", 2004, ["Horror"], ["ghost", "haunted-house"],
              "A family moves into a haunted house with a ghost", 6.5),
    ])


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_drops_stop_words(self):
        self.assertEqual(tokenize("The Quick and the Dead!"), ["quick", "dead"])

    def test_splits_hyphenated_words(self):
        self.assertEqual(tokenize("sci-fi mind-bending"), ["sci", "fi", "mind", "bending"])


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.rec = small_catalogue()

    def test_similar_movie_ranks_first(self):
        results = self.rec.recommend("Space Voyage", top_n=3)
        self.assertEqual(results[0].movie.title, "Star Journey")
        # Zero-similarity movies are excluded, so unrelated titles don't appear.
        self.assertNotIn("Kitchen Romance", [r.movie.title for r in results])
        self.assertTrue(all(r.score > 0 for r in results))

    def test_movie_never_recommends_itself(self):
        titles = [r.movie.title for r in self.rec.recommend("Space Voyage", top_n=10)]
        self.assertNotIn("Space Voyage", titles)

    def test_scores_are_cosine_range(self):
        for result in self.rec.recommend("Space Voyage", top_n=10):
            self.assertGreaterEqual(result.score, 0.0)
            self.assertLessEqual(result.score, 1.0)

    def test_substring_lookup_and_unknown_title(self):
        self.assertTrue(self.rec.recommend("space voy"))
        with self.assertRaises(ValueError):
            self.rec.recommend("Nonexistent Film")

    def test_ambiguous_substring_raises(self):
        with self.assertRaises(ValueError):
            self.rec.recommend("a")  # matches several titles

    def test_preferences_rank_matching_genre_first(self):
        results = self.rec.recommend_for_preferences("space planet exploration")
        self.assertIn(results[0].movie.title, {"Space Voyage", "Star Journey"})

    def test_preferences_with_unknown_words_raise(self):
        with self.assertRaises(ValueError):
            self.rec.recommend_for_preferences("underwater basket weaving championship")

    def test_similarity_is_symmetric_and_self_is_one(self):
        self.assertAlmostEqual(
            self.rec.similarity("Space Voyage", "Star Journey"),
            self.rec.similarity("Star Journey", "Space Voyage"),
        )
        self.assertAlmostEqual(self.rec.similarity("Space Voyage", "Space Voyage"), 1.0, places=6)

    def test_empty_catalogue_rejected(self):
        with self.assertRaises(ValueError):
            MovieRecommender([])


class DatasetTests(unittest.TestCase):
    def test_sample_dataset_loads_and_recommends_sensibly(self):
        movies = load_movies(DATA)
        self.assertGreaterEqual(len(movies), 35)
        rec = MovieRecommender(movies)
        top = rec.recommend("Inception", top_n=5)
        self.assertEqual(len(top), 5)
        # A sci-fi film should be among the closest matches to Inception.
        self.assertTrue(any("Sci-Fi" in r.movie.genres for r in top[:3]))
        animation = rec.recommend("Toy Story", top_n=3)
        self.assertTrue(any("Animation" in r.movie.genres for r in animation))


if __name__ == "__main__":
    unittest.main()
