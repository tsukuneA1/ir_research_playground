"""元語boost runを省メモリで再評価し、BM25・均等・SPLADE重みを比較する。"""

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

from run_original_term_boost import file_hash, write_json

TAGS = {
    "BM25": "bm25",
    "uniform": "original-boost-uniform-lambda1",
    "splade": "original-boost-splade-lambda1",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def independent_metrics(ranking: list[str], qrels: dict) -> dict:
    """実行時の評価関数とは独立に、保存された順位から4指標を算出する。"""
    positive = {d: g for d, g in qrels.items() if g > 0}
    ideal = sum(
        g / math.log2(i + 2)
        for i, g in enumerate(sorted(positive.values(), reverse=True)[:10])
    )
    dcg = sum(positive.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:10]))
    return {
        "ndcg@10": dcg / ideal if ideal else 0,
        "recall@100": sum(d in positive for d in ranking[:100]) / len(positive),
        "recall@1000": sum(d in positive for d in ranking[:1000]) / len(positive),
        "mrr@10": next(
            (1 / (i + 1) for i, d in enumerate(ranking[:10]) if d in positive), 0
        ),
    }


def verify_run(path: Path, meta: dict, metrics: dict) -> dict:
    """全行のハッシュ・連続順位・スコア・重複・自己一致・評価値を照合する。"""
    digest = hashlib.sha256()
    expected = set(meta["query_ids"])
    seen = set()
    qid, ranking, previous_score = None, [], math.inf
    row_count, max_error = 0, 0

    def finish():
        nonlocal max_error
        if qid is None:
            return
        require(qid not in seen, f"クエリが非連続です: {path}/{qid}")
        seen.add(qid)
        require(
            len(ranking) == len(set(ranking)) == meta["hit_counts"][qid],
            f"件数・重複不一致: {path}/{qid}",
        )
        require(len(ranking) <= meta["top_k"], "取得深さを超えています")
        require(
            not meta["exclude_self_match"] or qid not in ranking,
            "自己一致が含まれています",
        )
        if any(g > 0 for g in meta["qrels"][qid].values()):
            actual = independent_metrics(ranking, meta["qrels"][qid])
            for name, value in actual.items():
                error = abs(value - metrics["per_query"][qid][name])
                max_error = max(max_error, error)
                require(error < 1e-12, f"評価値不一致: {path}/{qid}/{name}")

    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            fields = raw.split()
            require(len(fields) == 6 and fields[1] == b"Q0", f"不正なrun形式: {path}")
            current, docid = fields[0].decode(), fields[2].decode()
            require(current in expected, f"対象外クエリ: {current}")
            if current != qid:
                finish()
                qid, ranking, previous_score = current, [], math.inf
            score = float(fields[4])
            require(int(fields[3]) == len(ranking) + 1, "順位が不連続です")
            require(
                math.isfinite(score) and score <= previous_score,
                "スコアが有限の降順値ではありません",
            )
            ranking.append(docid)
            previous_score = score
            row_count += 1
    finish()
    for current in expected - seen:
        require(meta["hit_counts"][current] == 0, "検索結果が欠落しています")
        if current in metrics["per_query"]:
            require(
                all(value == 0 for value in metrics["per_query"][current].values()),
                "0ヒットの評価値が0ではありません",
            )
    require(
        digest.hexdigest() == meta["run_sha256"] == metrics["run_sha256"],
        "runハッシュ不一致",
    )
    return {
        "rows": row_count,
        "sha256": digest.hexdigest(),
        "max_per_query_metric_error": max_error,
    }


def interval(delta: np.ndarray) -> list[float]:
    rng = np.random.default_rng(20261202)
    means = []
    for offset in range(0, 5000, 64):
        indices = rng.integers(0, len(delta), (min(64, 5000 - offset), len(delta)))
        means.extend(delta[indices].mean(axis=1))
    return np.quantile(means, [0.025, 0.975]).tolist()


def plot_comparison(results: dict, output: Path) -> None:
    """重み配分だけを変えた対応差と点別bootstrap区間を描く。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "scifact": "SciFact",
        "fiqa": "FiQA",
        "nfcorpus": "NFCorpus",
        "arguana": "ArguAna",
        "quora": "Quora",
        "msmarco": "MS MARCO dev",
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvline(0, color="0.4", linewidth=1)
    ticks, names = [], []
    for index, (name, result) in enumerate(results.items()):
        comparison = result["paired_ndcg"]["splade - uniform"]
        low, high = comparison["pointwise_bootstrap_ci95"]
        delta = comparison["mean_delta"]
        color = "#236a9f" if delta >= 0 else "#b26a16"
        ax.hlines(index, low, high, color=color, linewidth=2)
        ax.plot(delta, index, "o", color=color)
        ticks.append(index)
        names.append(f"{labels[name]} (n={result['queries']:,})")
    ax.set_yticks(ticks, names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean nDCG@10 difference: SPLADE weights - uniform weights")
    ax.set_title("Original-term boosting only: same selected terms, lambda=1")
    ax.grid(axis="x", alpha=0.2)
    fig.text(
        0.5,
        0.02,
        "Pointwise paired-bootstrap 95% intervals; 5,000 resamples. Exploratory; no multiplicity adjustment.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"weighting-difference.{extension}", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--dataset", action="append")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/original-boost-comparison")
    )
    args = parser.parse_args()
    results, table = {}, []
    for name in args.dataset or (
        "scifact",
        "fiqa",
        "nfcorpus",
        "arguana",
        "quora",
        "msmarco",
    ):
        meta, scores, provenance = {}, {}, {}
        for method, tag in TAGS.items():
            path = args.results_dir / name / f"{tag}.run"
            meta[method] = json.loads(Path(str(path) + ".json").read_text())
            scores[method] = json.loads(Path(str(path) + ".metrics.json").read_text())
            if method == "BM25":
                require(
                    file_hash(path)
                    == meta[method]["run_sha256"]
                    == scores[method]["run_sha256"],
                    "BM25 runハッシュ不一致",
                )
            else:
                provenance[method] = verify_run(path, meta[method], scores[method])
            for key in (
                "query_ids",
                "queries",
                "qrels",
                "index",
                "index_path",
                "index_archive_md5",
                "analyzer",
                "collection",
                "k1",
                "b",
                "top_k",
                "hit_counts",
            ):
                require(
                    meta[method][key] == meta["BM25"][key],
                    f"基本条件の不一致: {name}/{key}",
                )
            require(
                set(scores[method]["per_query"]) == set(scores["BM25"]["per_query"]),
                "評価集合不一致",
            )
            for metric, mean in scores[method]["mean"].items():
                require(
                    abs(
                        fmean(
                            row[metric] for row in scores[method]["per_query"].values()
                        )
                        - mean
                    )
                    < 1e-12,
                    "平均値不一致",
                )
            provenance.setdefault(method, {}).update(
                metadata_sha256=file_hash(Path(str(path) + ".json")),
                metrics_sha256=file_hash(Path(str(path) + ".metrics.json")),
                run_sha256=meta[method]["run_sha256"],
            )
        require(
            meta["uniform"]["experiment"] == meta["splade"]["experiment"],
            "boost実験の条件不一致",
        )
        for qid, row in meta["uniform"]["per_query"].items():
            other = meta["splade"]["per_query"][qid]
            for key in (
                "surface_terms",
                "matched_surface_terms",
                "original_index_terms",
            ):
                require(row[key] == other[key], f"元語集合不一致: {name}/{qid}")
            terms, weighted = row["boost_terms"], other["boost_terms"]
            require(
                [t["term"] for t in terms] == [t["term"] for t in weighted],
                "条件間のboost語不一致",
            )
            if len(terms) <= 1:
                require(
                    scores["uniform"]["per_query"][qid]
                    == scores["splade"]["per_query"][qid],
                    "boost語が0または1語なのに重み条件間の評価値が異なります",
                )
            if not terms:
                require(
                    scores["splade"]["per_query"][qid]
                    == scores["BM25"]["per_query"][qid],
                    "boost語なしでBM25の評価値と異なります",
                )
            require(len({t["term"] for t in terms}) == len(terms), "boost索引語の重複")
            require(
                {t["term"] for t in terms}.issubset(row["original_index_terms"]),
                "追加索引語の混入",
            )
            require(
                {t["source_token"] for t in terms}.issubset(row["surface_terms"]),
                "非一致表記の混入",
            )
            if terms:
                total = sum(t["raw_weight"] for t in weighted)
                require(
                    all(abs(t["weight"] - 1 / len(terms)) < 1e-12 for t in terms),
                    "均等重み不一致",
                )
                require(
                    all(
                        abs(t["weight"] - t["raw_weight"] / total) < 1e-12
                        for t in weighted
                    ),
                    "正規化不一致",
                )
        qids = list(scores["BM25"]["per_query"])
        pairs = {}
        for left, right in combinations(TAGS, 2):
            delta = np.array(
                [
                    scores[right]["per_query"][q]["ndcg@10"]
                    - scores[left]["per_query"][q]["ndcg@10"]
                    for q in qids
                ]
            )
            pairs[f"{right} - {left}"] = {
                "mean_delta": float(delta.mean()),
                "pointwise_bootstrap_ci95": interval(delta),
                "improved": int((delta > 1e-12).sum()),
                "unchanged": int((np.abs(delta) <= 1e-12).sum()),
                "worsened": int((delta < -1e-12).sum()),
            }
        rows = list(meta["splade"]["per_query"].values())
        coverage = {
            "mean_surface_coverage": fmean(row["surface_coverage"] for row in rows),
            "micro_surface_coverage": sum(
                len(row["matched_surface_terms"]) for row in rows
            )
            / sum(len(row["surface_terms"]) for row in rows),
            "mean_boost_index_terms": fmean(len(row["boost_terms"]) for row in rows),
            "no_boost_queries": sum(not row["boost_terms"] for row in rows),
            "single_boost_queries": sum(len(row["boost_terms"]) == 1 for row in rows),
            "truncated_queries": sum(row["truncated"] for row in rows),
            "mean_weight_l1_distance_from_uniform": fmean(
                sum(
                    abs(term["weight"] - 1 / len(row["boost_terms"]))
                    for term in row["boost_terms"]
                )
                for row in rows
            ),
        }
        means = {method: value["mean"] for method, value in scores.items()}
        results[name] = {
            "queries": len(qids),
            "means": means,
            "paired_ndcg": pairs,
            "coverage": coverage,
            "verification": provenance,
        }
        for method, values in means.items():
            table.append({"dataset": name, "method": method, **values})
        print(
            name,
            json.dumps(
                {
                    "ndcg": {m: v["ndcg@10"] for m, v in means.items()},
                    "pairs": pairs,
                    "coverage": coverage,
                }
            ),
            flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "comparison.json",
        {
            "parameters": {
                "lambda": 1,
                "top_k_selection": None,
                "new_terms_added": False,
                "ranking_original_query_preserved": True,
            },
            "bootstrap": {
                "samples": 5000,
                "seed": 20261202,
                "interval": "pointwise percentile paired bootstrap",
                "multiplicity_adjustment": None,
            },
            "scope": "exploratory fixed-setting comparison using previously observed evaluation sets; no parameter tuning; not expansion-term weighting",
            "implementation_sha256": file_hash(Path(__file__)),
            "datasets": results,
        },
    )
    with (args.output_dir / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    plot_comparison(results, args.output_dir)


if __name__ == "__main__":
    main()
