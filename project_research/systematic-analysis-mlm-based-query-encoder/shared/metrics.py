from collections.abc import Mapping, Sequence, Set
from statistics import mean

type Run = Mapping[str, Sequence[str]]
type Qrels = Mapping[str, Set[str]]


def rr_per_query(run: Run, qrels: Qrels, *, k: int = 10) -> dict[str, float]:
    """Return RR@k for each judged query, including misses and missing results."""
    if not qrels:
        raise ValueError("qrels must contain at least one query")
    if k < 1:
        raise ValueError("k must be positive")

    scores = {}
    for query_id, relevant_ids in qrels.items():
        scores[query_id] = 0.0
        for rank, doc_id in enumerate(run.get(query_id, ())[:k], start=1):
            if doc_id in relevant_ids:
                scores[query_id] = 1.0 / rank
                break
    return scores


def mrr(run: Run, qrels: Qrels, *, k: int = 10) -> float:
    """Mean reciprocal rank over all queries in qrels."""
    return mean(rr_per_query(run, qrels, k=k).values())
