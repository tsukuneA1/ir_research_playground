"""保存済み評価値を、切り詰め前WordPiece数の固定幅区間で比較する。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from retrieval_datasets import DATASETS
from splade_model import MODEL_REVISION

METRICS = ("ndcg@10", "recall@100", "recall@1000", "mrr@10")
QE_TAG = "splade-splade-k5-lambda1"


def load_inputs(root: Path, dataset: str) -> tuple[list[dict], dict]:
    """クエリ対応・条件・記録されたrunハッシュを照合して評価値を読む。"""
    records, provenance = {}, {}
    for tag in ("bm25", QE_TAG):
        paths = {
            "metadata": root / dataset / f"{tag}.run.json",
            "metrics": root / dataset / f"{tag}.run.metrics.json",
        }
        records[tag] = {}
        provenance[tag] = {}
        for kind, path in paths.items():
            payload = path.read_bytes()
            records[tag][kind] = json.loads(payload)
            provenance[tag][kind] = {
                "path": str(path),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        meta, scores = records[tag]["metadata"], records[tag]["metrics"]
        if meta["run_sha256"] != scores["run_sha256"]:
            raise ValueError(f"runハッシュの記録が一致しません: {dataset}/{tag}")
        provenance[tag]["recorded_run_sha256"] = meta["run_sha256"]
    base, qe = records["bm25"], records[QE_TAG]
    for key in (
        "query_ids",
        "queries",
        "qrels",
        "index",
        "collection",
        "k1",
        "b",
        "top_k",
    ):
        if base["metadata"][key] != qe["metadata"][key]:
            raise ValueError(f"手法間の条件が一致しません: {dataset}/{key}")
    meta = qe["metadata"]
    if (
        meta["splade"]["revision"] != MODEL_REVISION
        or (meta["k"], meta["expansion_weight"], meta["weighting"]) != (5, 1, "splade")
        or meta.get("expansion_filter", {}).get("max_df_ratio") is not None
    ):
        raise ValueError(f"想定外のQE設定です: {dataset}")
    expected = {
        qid
        for qid in meta["query_ids"]
        if any(g > 0 for g in meta["qrels"][qid].values())
    }
    if any(set(r["metrics"]["per_query"]) != expected for r in records.values()):
        raise ValueError(f"評価クエリ集合が一致しません: {dataset}")
    rows = []
    for qid in meta["query_ids"]:
        if qid not in expected:
            continue
        info = meta["per_query"][qid]
        # 固定BERTトークナイザのsingleテンプレートは[CLS] A [SEP]。
        length = info["original_token_count"] - 2
        if length < 1:
            raise ValueError(f"内容tokenがありません: {dataset}/{qid}")
        row = {"query_id": qid, "tokens": length, "truncated": info["truncated"]}
        for metric in METRICS:
            b = base["metrics"]["per_query"][qid][metric]
            p = qe["metrics"]["per_query"][qid][metric]
            if not np.isfinite([b, p]).all():
                raise ValueError(f"非有限の評価値です: {dataset}/{qid}")
            row.update(
                {f"bm25_{metric}": b, f"qe_{metric}": p, f"delta_{metric}": p - b}
            )
        rows.append(row)
    return rows, provenance


def bootstrap_interval(values: np.ndarray, samples: int, rng) -> list[float] | None:
    """対応差をクエリ単位で再標本化する。1件の区間は推定しない。"""
    if len(values) < 2:
        return None
    means = []
    for start in range(0, samples, 64):
        indices = rng.integers(0, len(values), (min(64, samples - start), len(values)))
        means.extend(values[indices].mean(axis=1))
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize(rows: list[dict], width: int, samples: int, seed: int) -> list[dict]:
    """1始まりの非重複区間を作り、空区間と少数件の区間も明示する。"""
    result = []
    for low in range(1, max(r["tokens"] for r in rows) + 1, width):
        high = low + width - 1
        subset = [r for r in rows if low <= r["tokens"] <= high]
        group = {
            "token_low": low,
            "token_high": high,
            "count": len(subset),
            "low_count": len(subset) < 30,
        }
        if subset:
            delta = np.array([r["delta_ndcg@10"] for r in subset])
            group.update(
                improved=int((delta > 1e-12).sum()),
                unchanged=int((np.abs(delta) <= 1e-12).sum()),
                worsened=int((delta < -1e-12).sum()),
                truncated=sum(r["truncated"] for r in subset),
                ndcg_delta_ci95=bootstrap_interval(
                    delta,
                    samples,
                    np.random.default_rng(np.random.SeedSequence([seed, low])),
                ),
            )
            for metric in METRICS:
                for method in ("bm25", "qe", "delta"):
                    key = f"{method}_{metric}"
                    group[key] = float(np.mean([r[key] for r in subset]))
        result.append(group)
    if sum(g["count"] for g in result) != len(rows):
        raise ValueError("区間への振り分けでクエリ数が変わりました")
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    """全行の列を保ち、空区間もCSVに保存する。"""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(datasets: dict, output: Path) -> None:
    """改善幅の点別区間とクエリ数を、データセット別に描く。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = min(3, len(datasets))
    blocks = (len(datasets) + columns - 1) // columns
    fig, axes = plt.subplots(
        2 * blocks,
        columns,
        figsize=(5 * columns, 6 * blocks + 0.5),
        squeeze=False,
        gridspec_kw={"height_ratios": [2, 1] * blocks},
    )
    labels = {
        "msmarco": "MS MARCO dev",
        "fiqa": "FiQA",
        "scifact": "SciFact",
        "arguana": "ArguAna",
        "quora": "Quora",
        "nfcorpus": "NFCorpus",
    }
    for position, (name, record) in enumerate(datasets.items()):
        block, column = divmod(position, columns)
        upper, lower = axes[2 * block : 2 * block + 2, column]
        groups = record["groups"]
        upper.axhline(0, color="0.4", linewidth=1)
        for group in groups:
            if not group["count"]:
                continue
            x = (group["token_low"] + group["token_high"]) / 2
            y = group["delta_ndcg@10"]
            color = "#b26a16" if group["low_count"] else "#236a9f"
            ci = group["ndcg_delta_ci95"]
            if ci is not None:
                upper.vlines(x, *ci, color=color, linewidth=1.2)
            upper.plot(
                x,
                y,
                "o",
                color=color,
                markerfacecolor="white" if group["low_count"] else color,
                markersize=5,
            )
        xs = [(g["token_low"] + g["token_high"]) / 2 for g in groups]
        lower.bar(
            xs,
            [g["count"] for g in groups],
            width=2.5,
            color=["#b26a16" if g["low_count"] else "#236a9f" for g in groups],
        )
        upper.set_title(f"{labels.get(name, name)} (n={record['query_count']:,})")
        upper.set_ylabel("Mean nDCG@10 difference (QE - BM25)")
        lower.set_ylabel("Query count")
        lower.set_xlabel("Original WordPiece tokens, excluding [CLS]/[SEP]")
        for axis in (upper, lower):
            axis.grid(axis="y", alpha=0.2)
            axis.set_xlim(0, groups[-1]["token_high"] + 1)
            if record["truncated"]:
                axis.axvline(254, color="0.4", linestyle="--", linewidth=1)
        if record["truncated"]:
            upper.text(
                0.98,
                0.98,
                f"Truncated: {record['truncated']:,}\nDashed line: 254 content tokens",
                transform=upper.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
    for position in range(len(datasets), blocks * columns):
        block, column = divmod(position, columns)
        for axis in axes[2 * block : 2 * block + 2, column]:
            axis.set_visible(False)
    fig.suptitle("SPLADE QE (k=5, lambda=1): non-overlapping 3-token bins")
    fig.text(
        0.5,
        0.015,
        "Bars: pointwise paired-bootstrap 95% intervals (5,000 resamples). Orange/open: n < 30. Exploratory; no multiplicity adjustment.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"query-length.{extension}", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/query-length-window3")
    )
    args = parser.parse_args()
    names = args.dataset or [
        "msmarco",
        "fiqa",
        "scifact",
        "arguana",
        "quora",
        "nfcorpus",
    ]
    if len(names) != len(set(names)):
        parser.error("データセットが重複しています")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for name in names:
        rows, provenance = load_inputs(args.results_dir, name)
        groups = summarize(rows, 3, 5000, 20261130)
        datasets[name] = {
            "query_count": len(rows),
            "truncated": sum(r["truncated"] for r in rows),
            "mean_delta_ndcg": float(np.mean([r["delta_ndcg@10"] for r in rows])),
            "groups": groups,
            "inputs": provenance,
        }
        write_csv(args.output_dir / f"{name}-per-query.csv", rows)
        write_csv(args.output_dir / f"{name}-bins.csv", groups)
        print(
            name,
            json.dumps(
                {
                    k: v
                    for k, v in datasets[name].items()
                    if k not in ("groups", "inputs")
                }
            ),
            flush=True,
        )
    report = {
        "length_definition": "original tokenizer WordPiece count before truncation, minus [CLS] and [SEP]",
        "binning": "non-overlapping [1,3], [4,6], ...",
        "bootstrap": {
            "samples": 5000,
            "seed": 20261130,
            "interval": "pointwise percentile paired bootstrap",
            "multiplicity_adjustment": None,
        },
        "low_count_threshold": 30,
        "scope": "exploratory post-hoc analysis; intervals are not evidence of length-by-method interaction",
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "datasets": datasets,
    }
    (args.output_dir / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    plot(datasets, args.output_dir)


if __name__ == "__main__":
    main()
