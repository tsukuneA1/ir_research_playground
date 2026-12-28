"""Convert SPLADE-v3 topics to the same JSONL schema as the passages."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


def convert(topics, queries, output):
    with queries.open(encoding="utf-8") as source:
        if queries.suffix == ".jsonl":
            texts = {
                str(row["query_id"]): row["text"]
                for row in map(json.loads, source)
            }
        else:
            texts = dict(line.rstrip("\n").split("\t", 1) for line in source)

    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        try:
            with topics.open(encoding="utf-8") as source:
                for line in source:
                    query_id, tokens = line.rstrip("\n").split("\t")
                    record = {
                        "id": query_id,
                        "content": texts.pop(query_id),
                        "vector": Counter(tokens.split()),
                    }
                    target.write(json.dumps(record, ensure_ascii=False) + "\n")
            if texts:
                raise ValueError(f"Missing topics for {len(texts)} queries")
            target.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topics", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.topics, args.queries, args.output)
