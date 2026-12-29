import gzip
import json
import pickletools
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent / "data" / "msmarco-hard-negatives"
CANDIDATES = DATA / "msmarco-hard-negatives.jsonl.gz"
SCORES = DATA / "cross-encoder-ms-marco-MiniLM-L-6-v2-scores.pkl.gz"

@dataclass
class Example:
    query: str
    doc_ids: list[str]
    teacher_margins: list[float]

def teacher_rows():
    with gzip.open(SCORES, "rb") as source:
        scores = {}

        for op, value, _ in pickletools.genops(source):
            if op.name in {"BIGINT", "BIGINT1", "BIGINT2"}:
                key = value
            elif op.name == "EMPTY_DICT":
                qid = key
                scores = {}
            elif op.name == "BINFLOAT":
                scores[key] = value
            elif op.name in {"SETITEMS", "SETITEM"} and scores:
                yield qid, scores
                scores = {}

def examples(query_path: Path, k: int = 4):
    queries = {
        int(row["query_id"]): row["query"]
        for batch in pq.ParquetFile(query_path).iter_batches()
        for row in batch.to_pylist()
    }

    with gzip.open(CANDIDATES, "rt", encoding="utf-8") as source:
        for line, (qid, scores) in zip(source, teacher_rows(), strict=True):
            row = json.loads(line)
            if qid != row["qid"]:
                raise ValueError(f"Query ID mismatch: {qid} != {row['qid']}")
            
            positives = [pid for pid in row["pos"] if pid in scores]
            negatives = [
                pid for pid in row["neg"]["bm25"]
                if pid in scores and pid not in row["pos"]
            ]

            if not positives or len(negatives) < k:
                continue

            positive = positives[0]
            negatives = negatives[:k]
            yield Example(
                query=queries[qid],
                doc_ids=[positive, *negatives],
                teacher_margins=[
                    scores[positive] - scores[pid] for pid in negatives
                ],
            )
