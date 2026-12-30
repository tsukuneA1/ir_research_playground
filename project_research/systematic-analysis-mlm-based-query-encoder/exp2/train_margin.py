import argparse
import time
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
        [row.query for row in batch],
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
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--steps", type=int)
    limit.add_argument("--seconds", type=int, help="Training time budget in seconds")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.steps is None and args.seconds is None:
        args.steps = 10
    if any(value is not None and value < 1 for value in (
        args.steps, args.seconds, args.batch_size, args.negatives
    )):
        parser.error("Limits, batch size and negatives must be positive")
    if not args.queries.is_file() or args.output.exists():
        parser.error("Expected an existing query file and a new output directory")

    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = QueryEncoder(args.model, mode="full").to(device)
    encoder.train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=2e-5, foreach=False)

    indexes = Path.home() / ".cache" / "pyserini" / "indexes"
    index_dir, = indexes.glob("lucene-inverted.msmarco-v1-passage-full.*")
    bm25 = BM25(encoder.tokenizer, index_dir)
    retriever = BM25Retriever(bm25)

    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    last_save = start
    step = 0
    try:
        batches = batched(
            examples(args.queries, k=args.negatives), args.batch_size
        )

        with ThreadPoolExecutor(max_workers=1) as pool:
            progress = tqdm(islice(batches, args.steps), total=args.steps, mininterval=30)
            for step, batch in enumerate(progress, start=1):
                optimizer.zero_grad(set_to_none=True)
                loss = train_step(encoder, retriever, batch, pool, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                optimizer.step()
                progress.set_postfix(loss=loss.item(), refresh=False)

                now = time.monotonic()
                elapsed = now - start
                if args.seconds and step == 20:
                    estimate = round(step * args.seconds / elapsed)
                    print(f"Estimated {estimate} steps in {args.seconds}s", flush=True)
                if args.seconds and elapsed >= args.seconds:
                    break
                if args.seconds and now - last_save >= 900:
                    save_checkpoint(encoder, args.output / f"step-{step:06d}")
                    last_save = time.monotonic()
    finally:
        bm25.close()

    if step == 0:
        raise RuntimeError("No training examples")
    save_checkpoint(encoder, args.output / "final")
    print(f"Finished {step} steps in {time.monotonic() - start:.1f}s")


def save_checkpoint(encoder, path):
    temporary = path.with_suffix(".tmp")
    temporary.mkdir()
    encoder.model.save_pretrained(temporary)
    encoder.tokenizer.save_pretrained(temporary)
    temporary.rename(path)
    print(f"Saved {path}", flush=True)

if __name__ == "__main__":
    main()

