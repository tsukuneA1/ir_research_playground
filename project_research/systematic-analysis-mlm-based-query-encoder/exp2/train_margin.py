import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from exp2.bm25 import BM25
from exp2.distillation_data import examples
from exp2.mlm_query_encoder import QueryEncoder
from exp2.retriever import BM25Retriever, Retriever

def train_step(encoder, retriever: Retriever, batch, pool, device):
    future = pool.submit(retriever.prepare, [row.doc_ids for row in batch])

    inputs = encoder.tokenizer(
        [row.query for row in batch]
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    query = encoder(
        inputs["input_ids"].to(device),
        inputs["attention_mask"].to(device),
    )

    docs = future.result().to(device)
    scores = torch.bmm(docs, query.unsqueeze(-1)).squeeze(-1)

    student = scores[:, :1] - scores[:, 1:]
    teacher = torch.tensor(
        [row.teacher_margins for row in batch],
        dtype=student.dtype,
        device=device,
    )
    return F.mse_loss(student, teacher)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = QueryEncoder(args.model, mode="full").to(device)
    encoder.train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=2e-5)

    indexes = Path.home() / ".cache" / "pyserini" / "indexes"
    index_dir, = indexes.glob("lucene-inverted.msmarco-v1-passage-full.*")
    bm25 = BM25(encoder.tokenizer, index_dir)
    retriever = BM25Retriever(bm25)

    try:
        batches = batched(
            examples(args.queries, k=args.negatives), args.batch_size
        )

        with ThreadPoolExecutor(max_workers=1) as pool:
            progress = tqdm(islice(batches, args.steps), total=args.steps)
            for batch in progress:
                optimizer.zero_grad(set_to_none=True)
                loss = train_step(encoder, retriever, batch, pool, device)
                loss.backward()
                optimizer.step()
                progress.set_postfix(loss=loss.item())
    finally:
        bm25.close()

    args.output.mkdir(parents=True, exist_ok=False)
    encoder.model.save_pretrained(args.output)
    encoder.tokenizer.save_pretrained(args.output)

if __name__ == "__main__":
    main()

