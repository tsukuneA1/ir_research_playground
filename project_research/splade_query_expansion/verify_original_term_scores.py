"""少数の保存結果で、BM25元スコア＋元語boostの加算式を独立に照合する。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from run_original_term_boost import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append")
    args = parser.parse_args()
    print("Starting independent score check", flush=True)
    import jnius_config

    jnius_config.add_options("-Xmx512m", "-XX:ActiveProcessorCount=2")
    # Pyseriniのclasspath設定より先にjniusをimportするとJVMが誤設定で起動する。
    from pyserini.pyclass import autoclass  # noqa: I001
    from pyserini.search.lucene import LuceneSearcher
    from jnius import cast

    from bm25_baseline import configure_bm25

    records = []
    for dataset in args.dataset or (
        "scifact",
        "fiqa",
        "nfcorpus",
        "arguana",
        "quora",
        "msmarco",
    ):
        print("Checking", dataset, flush=True)
        root = Path("results") / dataset
        uniform = json.loads(
            (root / "original-boost-uniform-lambda1.run.json").read_text()
        )
        searcher = LuceneSearcher(uniform["index_path"])
        analyzer = configure_bm25(searcher, uniform["k1"], uniform["b"])
        native = autoclass("org.apache.lucene.search.IndexSearcher")(
            searcher.index_reader.reader
        )
        native.setSimilarity(searcher.object.get_similarity())
        term_class = autoclass("org.apache.lucene.index.Term")
        term_query = autoclass("org.apache.lucene.search.TermQuery")
        qids = uniform["query_ids"][:2]
        for mode in ("uniform", "splade"):
            path = root / f"original-boost-{mode}-lambda1.run"
            meta = json.loads(Path(str(path) + ".json").read_text())
            first = {qid: [] for qid in qids}
            with path.open() as stream:
                for line in stream:
                    qid, _, docid, rank, score, _ = line.split()
                    if qid not in first:
                        break
                    if int(rank) <= 3:
                        first[qid].append((docid, float(score)))
            for qid in qids:
                original = Counter(analyzer.analyze(meta["queries"][qid]))
                boosts = {
                    t["term"]: t["weight"]
                    for t in meta["per_query"][qid]["boost_terms"]
                }
                if not boosts.keys() <= original.keys():
                    raise ValueError("元クエリにない索引語があります")
                for docid, actual in first[qid]:
                    internal_id = searcher.index_reader.convert_collection_docid_to_internal_docid(
                        docid
                    )
                    values = {
                        term: float(
                            native.explain(
                                cast(
                                    "org.apache.lucene.search.Query",
                                    term_query(term_class("contents", term)),
                                ),
                                int(internal_id),
                            )
                            .getValue()
                            .doubleValue()
                        )
                        for term in original
                    }
                    base = sum(count * values[term] for term, count in original.items())
                    extra = meta["experiment"]["lambda"] * sum(
                        weight * values[term] for term, weight in boosts.items()
                    )
                    error = abs(actual - base - extra)
                    # 保存APIの1e-4丸め・1e-6同点調整とfloat32計算の差を許す。
                    if error > 1e-3:
                        raise ValueError(
                            f"スコア式不一致: {dataset}/{mode}/{qid}/{docid}/{error}"
                        )
                    records.append(
                        {
                            "dataset": dataset,
                            "mode": mode,
                            "qid": qid,
                            "docid": docid,
                            "saved_score": actual,
                            "original_bm25": base,
                            "boost_contribution": extra,
                            "absolute_error": error,
                        }
                    )
        searcher.close()
        print("Verified", dataset, flush=True)
    output = Path("results/original-boost-comparison/score-cross-check.json")
    write_json(
        output,
        {
            "checked_documents": len(records),
            "max_absolute_error": max(row["absolute_error"] for row in records),
            "tolerance": 0.001,
            "records": records,
        },
    )
    print(
        "Score formula verified:",
        len(records),
        "documents; max error",
        max(row["absolute_error"] for row in records),
        flush=True,
    )


if __name__ == "__main__":
    main()
