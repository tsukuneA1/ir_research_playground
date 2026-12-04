"""保存済みのクエリ別評価値を読み、データセットごとのブロック化Tukey比較を保存する。"""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from retrieval_datasets import DATASETS
from tukey import blocked_tukey


def load_scores(path: Path, metric: str) -> tuple[dict[str, float], dict, dict]:
    """評価値と実行メタデータを照合し、クエリ別スコアと入力の識別情報を返す。"""
    if not str(path).endswith(".metrics.json"):
        raise ValueError("入力は.metrics.json形式で指定してください")
    payload = path.read_bytes()
    record = json.loads(payload)
    metadata_path = Path(str(path).removesuffix(".metrics.json") + ".json")
    metadata_bytes = metadata_path.read_bytes()
    meta = json.loads(metadata_bytes)
    if record["run_sha256"] != meta["run_sha256"]:
        raise ValueError(f"評価値と実行メタデータのrunハッシュが異なります: {path}")
    expected = {
        qid
        for qid in meta["query_ids"]
        if any(grade > 0 for grade in meta["qrels"][qid].values())
    }
    if (
        len(meta["query_ids"]) != len(set(meta["query_ids"]))
        or set(record["per_query"]) != expected
    ):
        raise ValueError(f"評価対象クエリが一致しません: {path}")
    scores = {qid: row[metric] for qid, row in record["per_query"].items()}
    if not scores or not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"有限の評価値がありません: {path}")
    if not math.isclose(
        sum(scores.values()) / len(scores), record["mean"][metric], abs_tol=1e-12
    ):
        raise ValueError(f"クエリ別評価値と平均値が一致しません: {path}")
    provenance = {
        "metrics": str(path),
        "metrics_sha256": hashlib.sha256(payload).hexdigest(),
        "metadata": str(metadata_path),
        "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "run_sha256": record["run_sha256"],
    }
    return scores, meta, provenance


def main() -> None:
    """各データセットの同一クエリで手法を比較し、平均差・p値・区間を保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument(
        "--method",
        action="append",
        metavar="NAME=METRICS_FILENAME",
        help="データセットの結果ディレクトリ内の評価JSON。2手法以上を指定",
    )
    parser.add_argument(
        "--metric",
        default="ndcg@10",
        choices=("ndcg@10", "recall@100", "recall@1000", "mrr@10"),
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or (
        args.results_dir / "all-datasets" / f"tukey-{args.metric.replace('@', '')}.json"
    )
    methods = {}
    for item in args.method or (
        "BM25=bm25.run.metrics.json",
        "SPLADE QE=splade-splade-k5-lambda1.run.metrics.json",
    ):
        name, separator, filename = item.partition("=")
        if not separator or not name or not filename or name in methods:
            parser.error("--methodは重複しないNAME=METRICS_FILENAMEで指定してください")
        methods[name] = filename
    if len(methods) < 2:
        parser.error("2手法以上指定してください")
    datasets = args.dataset or list(DATASETS)
    if len(datasets) != len(set(datasets)):
        parser.error("データセットが重複しています")
    results = {}
    for dataset in datasets:
        scores, inputs = {}, {}
        reference = None
        for name, filename in methods.items():
            path = args.results_dir / dataset / filename
            values, meta, provenance = load_scores(path, args.metric)
            if (
                path.resolve() == args.output.resolve()
                or Path(provenance["metadata"]).resolve() == args.output.resolve()
            ):
                parser.error("出力先を入力と同じにできません")
            identity = {
                key: meta[key]
                for key in (
                    "query_ids",
                    "qrels",
                    "index",
                    "collection",
                    "k1",
                    "b",
                    "top_k",
                )
            }
            if reference is None:
                reference = identity
            if identity != reference:
                raise ValueError(
                    f"手法間でデータ・基本検索設定が一致しません: {dataset}"
                )
            scores[name], inputs[name] = values, provenance
        result = blocked_tukey(scores, alpha=args.alpha)
        results[dataset] = {**asdict(result), "inputs": inputs}
        print(
            dataset,
            json.dumps(results[dataset]["comparisons"], ensure_ascii=False),
            flush=True,
        )
    output = {
        "created_at": datetime.now(UTC).isoformat(),
        "metric": args.metric,
        "model": "score ~ query + method (balanced additive complete-block model)",
        "family": "all provided method pairs within each dataset for the selected metric",
        "cross_dataset_adjustment": None,
        "cross_metric_adjustment": None,
        "two_method_note": "one comparison per dataset; equivalent to a two-sided paired t-test",
        "scipy": version("scipy"),
        "numpy": version("numpy"),
        "implementation_sha256": hashlib.sha256(
            Path(__file__).with_name("tukey.py").read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "datasets": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
