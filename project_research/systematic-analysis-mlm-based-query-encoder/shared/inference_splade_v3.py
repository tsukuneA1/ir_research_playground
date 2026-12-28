import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

def read_batches(path, batch_size, limit=None):
    with open(path, encoding="utf-8") as f:
        records = (json.loads(line) for line in f if line.strip())
        if limit is not None:
            records = islice(records, limit)
        while batch := list(islice(records, batch_size)):
            yield batch


class SpladeEncoder:
    def __init__(self, model_name, device, max_length, revision=None):
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision
        )
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_name, revision=revision
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        special_mask = inputs.pop("special_tokens_mask").bool()

        original_mask = inputs["attention_mask"].bool() & ~special_mask
        originals = [
            sorted(set(ids[mask].tolist()))
            for ids, mask in zip(inputs["input_ids"], original_mask)
        ]

        inputs = inputs.to(self.device)
        logits = self.model(**inputs).logits

        logits = logits.masked_fill(
            ~inputs["attention_mask"].bool().unsqueeze(-1), float("-inf")
        )
        vectors = torch.log1p(logits.amax(dim=1).relu()).cpu()

        results = []
        for vector, original_ids in zip(vectors, originals):
            indices = vector.nonzero(as_tuple=True)[0]
            weights = vector[indices].tolist()
            sparse = dict(zip(map(str, indices.tolist()), weights))
            results.append((sparse, original_ids))
        return results

def query_ablation(vector, original_ids, mode):
    original = {str(t) for t in original_ids}
    if mode not in {"binary", "weighting", "expansion", "full"}:
        raise ValueError(f"Unknown ablation mode: {mode}")
    if mode in {"binary", "expansion"}:
        result = {t: 1.0 for t in sorted(original, key=int)}
    else:
        result = {t: w for t, w in vector.items() if t in original}
    if mode in {"expansion", "full"}:
        result.update({t: w for t, w in vector.items() if t not in original})
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=["query", "doc"], required=True)
    parser.add_argument("--model", default="naver/splade-v3")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default=None, help="cpu, cuda, etc.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.batch_size < 1 or not 1 <= args.max_length <= 512:
        parser.error("batch-size must be positive and max-length must be 1..512")
    if args.limit is not None and args.limit < 0:
        parser.error("limit must be nonnegative")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = SpladeEncoder(
        args.model, device, args.max_length, args.revision
    )
    id_key = "query_id" if args.kind == "query" else "doc_id"
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Fail rather than silently overwrite an existing run.
    with open(args.output, "x", encoding="utf-8") as out:
        with tqdm(total=args.limit, unit="texts") as progress:
            for batch in read_batches(args.input, args.batch_size, args.limit):
                encoded = encoder.encode([record["text"] for record in batch])
                for record, (vector, original_ids) in zip(batch, encoded):
                    row = {
                        id_key: record[id_key],
                        "vector": vector,
                    }
                    if args.kind == "query":
                        row["original_token_ids"] = original_ids
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                progress.update(len(batch))


if __name__ == "__main__":
    main()
