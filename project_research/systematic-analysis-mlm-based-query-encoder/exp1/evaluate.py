"""Evaluate a SPLADE-v3 query ablation on MS MARCO Passage dev."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from dataset.msmarco.qrels import load_qrels
from shared.metrics import Run, rr_per_query
from shared.search import ImpactSearcher, QueryVector

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR.parent / "dataset" / "msmarco" / "data"
TOPICS = DATA_DIR / "splade-v3" / "topics.msmarco-passage.dev-subset.splade-v3.jsonl"
METHODS = ("no_query_encoding", "selection_only", "only_weighting", "only_expansion", "full")
K = 10


def load_queries(method: str) -> Iterator[tuple[str, QueryVector]]:
    if method == "full":
        with TOPICS.open(encoding="utf-8") as source:
            for row in map(json.loads, source):
                yield row["id"], row["vector"]
        return

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("naver/splade-v3")
    if method == "no_query_encoding":
        with (DATA_DIR / "queries.jsonl").open(encoding="utf-8") as source:
            for row in map(json.loads, source):
                yield row["query_id"], dict.fromkeys(tokenizer.tokenize(row["text"]), 1)
        return

    with TOPICS.open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            original = set(tokenizer.tokenize(row["content"]))
            vector = row["vector"]
            if method == "only_expansion":
                query = dict.fromkeys(original.union(vector), 1)
            elif method == "only_weighting":
                query = {token: weight for token, weight in vector.items() if token in original}
            else:
                query = dict.fromkeys(original.intersection(vector), 1)
            yield row["id"], query


def save_results(method: str, run: Run, scores: dict[str, float]) -> None:
    output = EXP_DIR / "results" / method
    output.mkdir(parents=True, exist_ok=True)
    average = mean(scores.values())
    summary = {"method": method, "queries": len(scores), "mrr@10": average}

    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        with (staging / "queries.jsonl").open("w", encoding="utf-8") as target:
            for query_id, score in scores.items():
                record = {
                    "query_id": query_id,
                    "rr@10": score,
                    "top10_doc_ids": list(run.get(query_id, ())[:K]),
                }
                target.write(json.dumps(record) + "\n")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        for name in ("queries.jsonl", "summary.json"):
            (staging / name).replace(output / name)

    print(f"MRR@10 = {average:.4f}")
    print(f"Results saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()

    qrels = load_qrels(DATA_DIR / "qrels.jsonl")
    searcher = ImpactSearcher(EXP_DIR / "indexes" / "splade-v3")
    try:
        run = searcher.search_all_in_batch(load_queries(args.method), k=K, threads=4)
    finally:
        searcher.close()

    scores = rr_per_query(run, qrels, k=K)
    save_results(args.method, run, scores)


if __name__ == "__main__":
    main()
