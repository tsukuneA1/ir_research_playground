"""表記一致とstem一致の区別、全語採用、重み比較の条件を検証する。"""

import unittest

from original_term_boost import apply_weighting, select_original_terms
from splade_query import SparseQuery, TokenWeight


class SurfaceAnalyzer:
    def analyze(self, text):
        return ["studies", "running", "runs", "missing", "piece", "stopped"]


class IndexAnalyzer:
    def analyze(self, text):
        return {
            "query": ["studi", "run", "run", "missing", "piec", "stop"],
            "studies": ["studi"],
            "running": ["run"],
            "runs": ["run"],
            "missing": ["missing"],
            "piece": ["piec"],
            "stopped": ["stop"],
        }[text]


class Reader:
    def get_term_counts(self, term, analyzer=None):
        if analyzer is not None:
            raise AssertionError("再stemmingをしてはいけません")
        return (0, 0) if term == "missing" else (1, 1)


def encoded(tokens):
    return SparseQuery(
        "query",
        [],
        20,
        10,
        True,
        [
            TokenWeight(
                i, token, weight, False, token == "[SEP]", token.startswith("##")
            )
            for i, (token, weight) in enumerate(tokens)
        ],
    )


class OriginalTermTests(unittest.TestCase):
    def test_surface_match_precedes_stemming_and_excludes_expansion(self):
        result = select_original_terms(
            encoded(
                [
                    ("study", 100),
                    ("studies", 2),
                    ("run", 100),
                    ("running", 3),
                    ("runs", 5),
                    ("novel", 100),
                    ("missing", 100),
                    ("##piece", 100),
                    ("[SEP]", 100),
                ]
            ),
            SurfaceAnalyzer(),
            IndexAnalyzer(),
            Reader(),
        )
        self.assertEqual([t.term for t in result.terms], ["run", "studi"])
        self.assertEqual([t.source_token for t in result.terms], ["runs", "studies"])
        self.assertEqual(result.matched_surface_terms, ["running", "runs", "studies"])
        self.assertAlmostEqual(result.terms[0].weight, 5 / 7)
        self.assertAlmostEqual(sum(t.weight for t in result.terms), 1)

    def test_uniform_has_identical_terms_and_normalized_total(self):
        result = select_original_terms(
            encoded(
                [
                    ("studies", 2),
                    ("runs", 5),
                    ("piece", 1),
                    ("stopped", 0),
                ]
            ),
            SurfaceAnalyzer(),
            IndexAnalyzer(),
            Reader(),
        )
        self.assertEqual(len(result.terms), 3)
        uniform = apply_weighting(result.terms, "uniform")
        self.assertEqual([t.term for t in uniform], [t.term for t in result.terms])
        self.assertTrue(all(t.weight == 1 / 3 for t in uniform))
        self.assertEqual(apply_weighting(result.terms, "splade"), result.terms)

    def test_empty_and_invalid(self):
        result = select_original_terms(
            encoded([]), SurfaceAnalyzer(), IndexAnalyzer(), Reader()
        )
        self.assertEqual(result.terms, [])
        self.assertEqual(apply_weighting([], "uniform"), [])
        with self.assertRaises(ValueError):
            apply_weighting([], "invalid")
        with self.assertRaises(ValueError):
            select_original_terms(
                encoded([("novel", float("nan"))]),
                SurfaceAnalyzer(),
                IndexAnalyzer(),
                Reader(),
            )


if __name__ == "__main__":
    unittest.main()
