import json
from pathlib import Path

import ir_datasets
from datasets import load_dataset
from huggingface_hub import hf_hub_download

DATA_DIR = Path(__file__).resolve().parent / "data"


def dump_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record._asdict()) + "\n")


def main():
    DATA_DIR.mkdir(exist_ok=True)

    dev = ir_datasets.load("msmarco-passage/dev/small")
    dump_jsonl(DATA_DIR / "corpus.jsonl", dev.docs_iter())
    dump_jsonl(DATA_DIR / "queries.jsonl", dev.queries_iter())
    dump_jsonl(DATA_DIR / "qrels.jsonl", dev.qrels_iter())

    path = hf_hub_download(
        repo_id="sentence-transformers/msmarco-bm25",
        repo_type="dataset",
        filename="triplet-hard/train-00000-of-00029.parquet",
        revision="ce8a493a65af5e872c3c92f72a89e2e99e175f02",
    )
    train = load_dataset("parquet", data_files=path, split="train")
    train = train.shuffle(seed=42).select(range(min(100_000, len(train))))
    train.to_json(DATA_DIR / "train.jsonl")


if __name__ == "__main__":
    main()
