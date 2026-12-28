import json
from pathlib import Path

def load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}

    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            relevant_ids = qrels.setdefault(row["query_id"], set())

            if row["relevance"] > 0:
                relevant_ids.add(row["doc_id"])

    return qrels

