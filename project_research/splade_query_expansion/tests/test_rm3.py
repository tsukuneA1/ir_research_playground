"""RM3の文書選別条件と、保存済みrun・キャッシュの入力整合性を確認する。"""

import hashlib
import tempfile
import unittest
from pathlib import Path

from bm25_baseline import Hit
from rm3 import Rm3Feedback, Rm3Term, validate_feedback, validate_parameters
from run_rm3 import load_cached_feedback, load_feedback_documents, save_cached_feedback


class Rm3Tests(unittest.TestCase):
    def test_parameter_validation(self) -> None:
        for arguments in (
            (0, 10, 0.5),
            (10, 0, 0.5),
            (10, 10, -0.1),
            (10, 10, 1.1),
            (10, 10, float("nan")),
        ):
            with self.assertRaises(ValueError):
                validate_parameters(*arguments)
        validate_parameters(10, 10, 0.5)

    def test_feedback_self_match_depends_on_id_policy(self) -> None:
        hits = [Hit("42", 3), Hit("other", 2)]
        validate_feedback(hits, "42", False)
        with self.assertRaises(ValueError):
            validate_feedback(hits, "42", True)
        with self.assertRaises(ValueError):
            validate_feedback([Hit("d", 1), Hit("d", 1)], "q", False)
        with self.assertRaises(ValueError):
            validate_feedback([Hit("d", float("inf"))], "q", False)

    def test_baseline_reader_takes_top_docs_and_verifies_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "bm25.run"
            run.write_text("q Q0 a 1 3 tag\nq Q0 b 2 2 tag\nq Q0 c 3 1 tag\n")
            meta = {
                "run_sha256": hashlib.sha256(run.read_bytes()).hexdigest(),
                "hit_counts": {"q": 3, "empty": 0},
            }
            self.assertEqual(
                load_feedback_documents(run, meta, ["q", "empty"], 2),
                {"q": [Hit("a", 3), Hit("b", 2)], "empty": []},
            )
            run.write_text(run.read_text() + "unexpected Q0 x 1 1 tag\n")
            with self.assertRaises(ValueError):
                load_feedback_documents(run, meta, ["q"], 2)

    def test_feedback_cache_requires_same_conditions_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.json"
            model = Rm3Feedback("query", [Hit("a", 2)], [Rm3Term("term", 0.5)])
            identity = {"fb_docs": 10}
            save_cached_feedback(path, identity, model)
            self.assertEqual(load_cached_feedback(path, identity, "query"), model)
            self.assertIsNone(load_cached_feedback(path, {"fb_docs": 20}, "query"))
            self.assertIsNone(load_cached_feedback(path, identity, "different"))


if __name__ == "__main__":
    unittest.main()
