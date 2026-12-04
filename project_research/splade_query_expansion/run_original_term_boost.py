"""元語だけの均等boost・SPLADE boostを、既存キャッシュから逐次実験する。"""

import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from bm25_baseline import configure_bm25, search_query
from evaluation import evaluate_query
from original_term_boost import apply_weighting, select_original_terms
from retrieval_datasets import DATASETS
from run_bm25 import format_run, runtime_metadata
from run_splade_qe import cache_identity, load_cached_query
from splade_qe import build_expanded_query


def file_hash(path: Path) -> str:
    """大きなrunをメモリに展開せずSHA-256を計算する。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def run_dataset(name: str, args, identity: dict, hashes: dict) -> None:
    """両条件の語選択を共有し、索引・クエリ・取得深さをBM25と揃える。"""
    dataset = DATASETS[name]
    baseline_path = Path(f"results/{name}/bm25.run.json")
    baseline = json.loads(baseline_path.read_text())
    source = json.loads(
        Path(f"results/{name}/splade-splade-k5-lambda1.run.json").read_text()
    )
    if source["splade"] != identity:
        raise ValueError(f"既存実験と推論条件が異なります: {name}")
    for key in ("index", "queries", "qrels", "query_ids", "k1", "b", "top_k"):
        if baseline[key] != source[key]:
            raise ValueError(f"既存実験の条件が異なります: {name}/{key}")
    qids = baseline["query_ids"][: args.limit] if args.limit else baseline["query_ids"]
    experiment = {
        "name": "original-term-only boost",
        "lambda": args.boost_weight,
        "selection": "exact raw WordPiece token membership in unstemmed analyzed original query; all matching terms, no top-k",
        "surface_analyzer": "Anserini DefaultEnglishAnalyzer: no stemming, lowercase, English possessive handling, default stopwords",
        "index_mapping": "same Porter analyzer as BM25; require original query index term and df>0; merge same stem by max weight",
        "score": "B(q,d) + lambda * sum(normalized_weight(t) * B(t,d)); original BM25 query and repetitions preserved",
        "normalization": "sum weights = 1 within the same selected index terms for both methods",
        "reference_baseline_run_sha256": baseline["run_sha256"],
        "source_metadata_sha256": file_hash(baseline_path),
        "query_ids": qids,
        "splade": identity,
        "implementation_hashes": hashes,
    }
    paths = {
        mode: args.output_root
        / name
        / f"original-boost-{mode}-lambda{args.boost_weight:g}.run"
        for mode in ("uniform", "splade")
    }
    reusable = []
    for path in paths.values():
        meta_path, metrics_path = (
            Path(str(path) + ".json"),
            Path(str(path) + ".metrics.json"),
        )
        complete = path.exists() and meta_path.exists() and metrics_path.exists()
        if complete:
            meta = json.loads(meta_path.read_text())
            metrics = json.loads(metrics_path.read_text())
            if meta["experiment"] != experiment:
                raise ValueError(f"異なる条件の完了済み出力を上書きできません: {path}")
            if (
                file_hash(path) != meta["run_sha256"]
                or meta["run_sha256"] != metrics["run_sha256"]
            ):
                raise ValueError(f"完了済みrunのハッシュ不一致: {path}")
        reusable.append(complete)
    if all(reusable):
        print("REUSE", name, flush=True)
        return
    if any(reusable):
        raise ValueError(
            f"一方の条件だけ完了しています。別のoutput-rootを指定してください: {name}"
        )

    from pyserini.analysis import Analyzer, get_lucene_analyzer
    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher(baseline["index_path"])
    analyzer = configure_bm25(searcher, baseline["k1"], baseline["b"])
    surface = Analyzer(get_lucene_analyzer(stemming=False, stopwords=True))
    common = runtime_metadata(
        searcher,
        {"filename": baseline["index_archive"], "md5": baseline["index_archive_md5"]},
        dataset,
    )
    common.update(
        created_at=datetime.now(UTC).isoformat(),
        collection=baseline["collection"],
        k1=baseline["k1"],
        b=baseline["b"],
        top_k=baseline["top_k"],
        query_ids=qids,
        queries={qid: baseline["queries"][qid] for qid in qids},
        qrels={qid: baseline["qrels"][qid] for qid in qids},
        experiment=experiment,
        splade=identity,
        timing_policy="cache load and term selection shared; search times per mode recorded separately; no model inference",
    )
    state = {
        mode: {
            "per_query": {},
            "hit_counts": {},
            "scores": {},
            "digest": hashlib.sha256(),
        }
        for mode in paths
    }
    first_query_checks = []
    started = time.perf_counter()
    with ExitStack() as stack:
        streams = {}
        for mode, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            streams[mode] = stack.enter_context(Path(str(path) + ".tmp").open("wb"))
        for number, qid in enumerate(qids, 1):
            query = baseline["queries"][qid]
            query_start = time.perf_counter()
            encoded = load_cached_query(
                Path(f"results/{name}/splade-cache/{qid}.json"), identity, query
            )
            if encoded is None:
                raise ValueError(f"一致する推論キャッシュがありません: {name}/{qid}")
            load_seconds = time.perf_counter() - query_start
            selection_start = time.perf_counter()
            selected = select_original_terms(
                encoded, surface, analyzer, searcher.index_reader
            )
            selection_seconds = time.perf_counter() - selection_start
            if not {t.term for t in selected.terms}.issubset(
                selected.original_index_terms
            ):
                raise ValueError("元クエリにない索引語が含まれています")
            # 各索引の最初の2件で、共通クエリ構築のlambda=0を実索引上で確認する。
            if number <= 2:
                zero = build_expanded_query(query, analyzer, selected.terms, 0)
                direct = search_query(
                    searcher,
                    query,
                    qid,
                    baseline["top_k"],
                    exclude_self_match=dataset.exclude_self_match,
                )
                actual = search_query(
                    searcher,
                    zero,
                    qid,
                    baseline["top_k"],
                    exclude_self_match=dataset.exclude_self_match,
                )
                if actual != direct:
                    raise ValueError(f"lambda=0がBM25と一致しません: {name}/{qid}")
                first_query_checks.append(qid)
            # 常に一方が先に検索されることによる計測の偏りを抑える。
            modes = ("uniform", "splade") if number % 2 else ("splade", "uniform")
            for mode in modes:
                terms = apply_weighting(selected.terms, mode)
                search_start = time.perf_counter()
                lucene_query = build_expanded_query(
                    query, analyzer, terms, args.boost_weight
                )
                hits = search_query(
                    searcher,
                    lucene_query,
                    qid,
                    baseline["top_k"],
                    exclude_self_match=dataset.exclude_self_match,
                )
                search_seconds = time.perf_counter() - search_start
                raw = format_run(qid, hits, paths[mode].stem).encode()
                streams[mode].write(raw)
                state[mode]["digest"].update(raw)
                state[mode]["hit_counts"][qid] = len(hits)
                state[mode]["per_query"][qid] = {
                    "surface_terms": selected.surface_terms,
                    "original_index_terms": selected.original_index_terms,
                    "matched_surface_terms": selected.matched_surface_terms,
                    "boost_terms": [asdict(t) for t in terms],
                    "surface_coverage": len(selected.matched_surface_terms)
                    / len(selected.surface_terms)
                    if selected.surface_terms
                    else 0,
                    "lucene_query": lucene_query.toString(),
                    "original_token_count": encoded.original_token_count,
                    "used_token_count": encoded.used_token_count,
                    "truncated": encoded.truncated,
                    "cache_load_seconds": load_seconds,
                    "selection_seconds": selection_seconds,
                    "search_seconds": search_seconds,
                }
                if any(g > 0 for g in common["qrels"][qid].values()):
                    state[mode]["scores"][qid] = evaluate_query(
                        [hit.docid for hit in hits], common["qrels"][qid]
                    )
            if number % 100 == 0 or number == len(qids):
                print(
                    name,
                    f"{number}/{len(qids)}",
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    for mode, path in paths.items():
        Path(str(path) + ".tmp").replace(path)
        entry = state[mode]
        digest = entry["digest"].hexdigest()
        counts, per_query, scores = (
            entry["hit_counts"],
            entry["per_query"],
            entry["scores"],
        )
        meta = {
            **common,
            "weighting": mode,
            "run_sha256": digest,
            "per_query": per_query,
            "hit_counts": counts,
            "zero_hit_query_ids": [q for q, n in counts.items() if not n],
            "short_query_ids": [q for q, n in counts.items() if n < baseline["top_k"]],
            "no_boost_query_ids": [
                q for q, row in per_query.items() if not row["boost_terms"]
            ],
            "inference_cache_hits": len(qids),
            "elapsed_seconds_both_modes": elapsed,
            "lambda_zero_checked_query_ids": first_query_checks,
        }
        write_json(Path(str(path) + ".json"), meta)
        metrics = {
            "run": str(path),
            "metadata": str(path) + ".json",
            "run_sha256": digest,
            "retrieval_depth": baseline["top_k"],
            "evaluated_queries": len(scores),
            "ndcg_gain": "linear relevance grade; nonpositive and unjudged = 0",
            "relevant_threshold": "grade > 0",
            "mean": {
                metric: fmean(row[metric] for row in scores.values())
                for metric in next(iter(scores.values()))
            },
            "per_query": scores,
            "excluded_query_ids": [q for q in qids if q not in scores],
        }
        write_json(Path(str(path) + ".metrics.json"), metrics)
        print("SAVED", path, json.dumps(metrics["mean"]), flush=True)
    searcher.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--lambda", dest="boost_weight", type=float, default=1)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not math.isfinite(args.boost_weight) or args.boost_weight < 0:
        parser.error("lambdaは有限の非負値にしてください")
    if args.limit is not None and (
        args.limit < 1 or args.output_root == Path("results")
    ):
        parser.error("limitは正の整数で、動作確認用の別output-rootが必要です")
    names = args.dataset or [
        "scifact",
        "fiqa",
        "nfcorpus",
        "arguana",
        "quora",
        "msmarco",
    ]
    if len(names) != len(set(names)):
        parser.error("データセットが重複しています")
    import jnius_config

    jnius_config.add_options("-Xmx768m", "-XX:ActiveProcessorCount=2")
    hashes = {
        name: file_hash(Path(__file__).with_name(name))
        for name in (
            "original_term_boost.py",
            "run_original_term_boost.py",
            "splade_qe.py",
            "bm25_baseline.py",
            "run_splade_qe.py",
            "evaluation.py",
        )
    }
    identity = cache_identity()
    for name in names:
        run_dataset(name, args, identity, hashes)


if __name__ == "__main__":
    main()
