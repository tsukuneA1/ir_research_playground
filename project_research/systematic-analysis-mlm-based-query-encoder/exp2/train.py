import argparse
import json
from itertools import batched, islice
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from exp2.bm25 import BM25
from exp2.mlm_query_encoder import QueryEncoder

EXP_DIR = Path(__file__).resolve().parent
TRAIN = EXP_DIR.parent / "dataset" / "msmarco" / "data" / "train.jsonl"
INDEXES = Path.home() / ".cache" / "pyserini" / "indexes"

def train_step(encoder, bm25, batch, device):
    inputs = encoder.tokenizer(
        [row["query"] for row in batch],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    query_weights = encoder(
        inputs["input_ids"].to(device),
        inputs["attention_mask"].to(device),
    )

    documents = torch.stack([
        torch.stack([
            bm25.encode(row["positive"]),
            bm25.encode(row["negative"]),
        ])
        for row in batch
    ]).to(device)

    scores = torch.bmm(
        documents, query_weights.unsqueeze(-1)
    ).squeeze(-1)

    labels = torch.zeros(len(batch), dtype=torch.long, device=device)
    return F.cross_entropy(scores, labels)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--mode", choices=["full", "weighting"], default="full")
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = QueryEncoder("bert-base-uncased", mode=args.mode).to(device)
    encoder.train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=2e-5)

    index_dir, = INDEXES.glob("lucene-inverted.msmarco-v1-passage-full.*")
    bm25 = BM25(encoder.tokenizer, index_dir)

    try:
        with TRAIN.open(encoding="utf-8") as source:
            batches = batched(map(json.loads, source), args.batch_size)
            progress = tqdm(islice(batches, args.steps), total=args.steps)

            for batch in progress:
                optimizer.zero_grad(set_to_none=True)
                loss = train_step(encoder, bm25, batch, device)
                loss.backward()
                optimizer.step()
                progress.set_postfix(loss=f"{loss.item():.4f}")
    finally:
        bm25.close()

    output = EXP_DIR / "checkpoints" / f"bm25_{args.mode}"
    encoder.model.save_pretrained(output)
    encoder.tokenizer.save_pretrained(output)

if __name__ == "__main__":
    main()
