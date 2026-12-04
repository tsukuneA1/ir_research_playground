"""保存済みBM25の上位文書をRM3に渡し、run・PRF語モデル・再現条件を保存する。"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from bm25_baseline import Hit, configure_bm25
from retrieval_datasets import DATASETS, identify_dataset
from rm3 import Rm3Feedback, Rm3Retriever, Rm3Term, validate_parameters
from run_bm25 import format_run, runtime_metadata


def load_feedback_documents(
    path: Path,
    baseline: dict,
    qids: list[str],
    fb_docs: int,
) -> dict[str, list[Hit]]:
    """BM25 runを一度だけ走査して先頭fb_docs件を取り、ファイルのSHA-256を照合する。"""
    result = {qid: [] for qid in qids}
    wanted = {qid.encode(): qid for qid in qids}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            prefix, _, _ = raw.partition(b" ")
            if prefix not in wanted:
                continue
            fields = raw.decode().split()
            qid = wanted[prefix]
            if (
                len(fields) != 6
                or fields[1] != "Q0"
                or int(fields[3]) != len(result[qid]) + 1
            ):
                raise ValueError(f"フィードバック順位が不正です: {qid}")
            result[qid].append(Hit(fields[2], float(fields[4])))
            if len(result[qid]) == fb_docs:
                del wanted[prefix]
    if digest.hexdigest() != baseline["run_sha256"]:
        raise ValueError("BM25 runのハッシュがメタデータと一致しません")
    for qid, hits in result.items():
        if len(hits) != min(fb_docs, baseline["hit_counts"][qid]):
            raise ValueError(f"BM25のフィードバック候補数が一致しません: {qid}")
    return result


def load_cached_feedback(path: Path, identity: dict, query: str) -> Rm3Feedback | None:
    """同じ索引・実装・パラメータ・原文のRM3語モデルだけを復元する。"""
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record["identity"] != identity or record["feedback"]["query"] != query:
        return None
    model = record["feedback"]
    return Rm3Feedback(
        model["query"],
        [Hit(**hit) for hit in model["documents"]],
        [Rm3Term(**item) for item in model["terms"]],
    )


def save_cached_feedback(path: Path, identity: dict, feedback: Rm3Feedback) -> None:
    """モデル推定後すぐにクエリ単位のチェックポイントを原子的に保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {"identity": identity, "feedback": asdict(feedback)}, ensure_ascii=False
        )
        + "\n"
    )
    temporary.replace(path)


def main() -> None:
    """既存のBM25と同じ評価クエリ・索引・基本検索設定でRM3を実行する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--baseline-metadata", type=Path)
    parser.add_argument("--fb-docs", type=int, default=10)
    parser.add_argument("--fb-terms", type=int, default=10)
    parser.add_argument("--original-query-weight", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--query-id", action="append")
    parser.add_argument(
        "--limit", type=int, help="先頭の指定件数のみ処理する動作確認用"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    try:
        validate_parameters(args.fb_docs, args.fb_terms, args.original_query_weight)
    except ValueError as error:
        parser.error(str(error))
    if args.top_k < 1 or (args.limit is not None and args.limit < 1):
        parser.error("取得件数とlimitは正の整数にしてください")
    baseline_path = args.baseline_metadata or Path(
        f"results/{args.dataset or 'scifact'}/bm25.run.json"
    )
    baseline = json.loads(baseline_path.read_text())
    dataset = identify_dataset(baseline["index"], baseline["collection"])
    if args.dataset is not None and args.dataset != dataset.name:
        parser.error("データセットとBM25メタデータが一致しません")
    qids = args.query_id or baseline["query_ids"]
    if (
        not qids
        or len(qids) != len(set(qids))
        or set(qids) - set(baseline["query_ids"])
    ):
        parser.error("評価対象クエリが空、重複、またはBM25の対象外です")
    qids = qids[: args.limit] if args.limit else qids
    tag = f"rm3-fbdocs{args.fb_docs}-fbterms{args.fb_terms}-qw{args.original_query_weight:g}"
    output = args.output or Path(f"results/{dataset.name}/{tag}.run")
    if output.resolve() in (
        baseline_path.resolve(),
        baseline_path.with_suffix("").resolve(),
    ):
        parser.error("出力先をBM25入力と同じにはできません")
    cache_dir = args.cache_dir or Path(f"results/{dataset.name}/rm3-cache")
    first_pass = load_feedback_documents(
        baseline_path.with_suffix(""), baseline, qids, args.fb_docs
    )

    import jnius_config

    jnius_config.add_options("-Xmx768m", "-XX:ActiveProcessorCount=2")
    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher(baseline["index_path"])
    analyzer = configure_bm25(searcher, baseline["k1"], baseline["b"])
    retriever = Rm3Retriever(
        searcher,
        analyzer,
        fb_docs=args.fb_docs,
        fb_terms=args.fb_terms,
        original_query_weight=args.original_query_weight,
    )
    params = {
        "fb_docs": args.fb_docs,
        "fb_terms": args.fb_terms,
        "original_query_weight": args.original_query_weight,
        "filter_terms": True,
    }
    identity = {
        "rm3": params,
        "pyserini": version("pyserini"),
        "baseline_run_sha256": baseline["run_sha256"],
        "index_archive_md5": baseline["index_archive_md5"],
        "exclude_self_match": dataset.exclude_self_match,
        "implementation_sha256": hashlib.sha256(
            Path(__file__).with_name("rm3.py").read_bytes()
        ).hexdigest(),
    }
    metadata = runtime_metadata(
        searcher,
        {"filename": baseline["index_archive"], "md5": baseline["index_archive_md5"]},
        dataset,
    )
    if not metadata["has_document_vectors"]:
        raise RuntimeError("RM3には文書ベクトルを保持した索引が必要です")
    metadata.update(
        created_at=datetime.now(UTC).isoformat(),
        collection=dataset.collection,
        baseline_metadata=str(baseline_path),
        baseline_run_sha256=baseline["run_sha256"],
        k1=baseline["k1"],
        b=baseline["b"],
        top_k=args.top_k,
        rm3=params,
        feedback_source="saved BM25 top documents, no relevance labels",
        feedback_score_policy="saved Anserini BM25 scores after 1e-4 rounding and 1e-6 tie adjustment",
        feedback_self_match_excluded=dataset.exclude_self_match,
        query_ids=qids,
        queries={qid: baseline["queries"][qid] for qid in qids},
        qrels={qid: baseline["qrels"][qid] for qid in qids},
        rm3_implementation="io.anserini.rerank.lib.Rm3Reranker",
        query_repetition="first-stage BM25 preserves term frequency; RM3 original query uses L1-normalized term frequency",
        rm3_term_filter={
            "min_length": 2,
            "max_length": 20,
            "pattern": "[a-z0-9]+",
            "reject_df_ratio_greater_than": 0.1,
        },
        model_extraction_search_hits=1,
        cache_identity=identity,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    start = time.perf_counter()
    per_query, counts = {}, {}
    cache_hits = 0
    with temporary.open("w", encoding="utf-8") as stream:
        for number, qid in enumerate(qids, 1):
            query_start = time.perf_counter()
            query = baseline["queries"][qid]
            cache_path = cache_dir / f"{qid}.json"
            feedback = load_cached_feedback(cache_path, identity, query)
            cached = feedback is not None
            if feedback is None:
                feedback = retriever.estimate_feedback(
                    query,
                    qid,
                    first_pass[qid],
                    exclude_self_match=dataset.exclude_self_match,
                )
                save_cached_feedback(cache_path, identity, feedback)
            elif feedback.documents != first_pass[qid]:
                raise ValueError(f"RM3キャッシュとBM25の文書が一致しません: {qid}")
            display, hits = retriever.search(
                feedback,
                qid,
                top_k=args.top_k,
                exclude_self_match=dataset.exclude_self_match,
            )
            stream.write(format_run(qid, hits, tag))
            counts[qid] = len(hits)
            cache_hits += int(cached)
            per_query[qid] = {
                "feedback_documents": [asdict(hit) for hit in feedback.documents],
                "model_terms": [asdict(term) for term in feedback.terms],
                "lucene_query": display,
                "from_cache": cached,
                "elapsed_seconds": time.perf_counter() - query_start,
            }
            if number % 50 == 0 or number == len(qids):
                print(
                    f"RM3検索済み {number}/{len(qids)}（語モデルキャッシュ利用 {cache_hits}）",
                    flush=True,
                )
    temporary.replace(output)
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    metadata.update(
        elapsed_seconds=time.perf_counter() - start,
        rm3_model_cache_hits=cache_hits,
        per_query=per_query,
        hit_counts=counts,
        zero_hit_query_ids=[qid for qid, n in counts.items() if n == 0],
        short_query_ids=[qid for qid, n in counts.items() if n < args.top_k],
        run_sha256=digest.hexdigest(),
    )
    destination = Path(str(output) + ".json")
    destination.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    searcher.close()
    print("Saved:", output, "metadata:", destination)


if __name__ == "__main__":
    main()
