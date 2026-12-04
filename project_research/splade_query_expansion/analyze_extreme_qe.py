"""元のSPLADE QEの大幅改善例と対照例を抽出し、文書・語削除で診断する。"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from dataclasses import asdict
from pathlib import Path
from statistics import median

from bm25_baseline import configure_bm25, search_query
from evaluation import ndcg_at_k
from retrieval_datasets import DATASETS
from run_original_term_boost import file_hash, write_json
from splade_qe import ExpansionTerm, build_expanded_query

OUT = Path("results/qe-extremes-20261203")
QE = "splade-splade-k5-lambda1"
SEED = 20261203


def read(path):
    return json.loads(path.read_text())


def selected_rankings(path, selected, qrels, expected_hash):
    """全runをハッシュ照合し、抽出クエリの上位10件と全既知正例の順位を保持。"""
    result = {q: {"top10": [], "positive_ranks": {}} for q in selected}
    wanted = {q.encode(): q for q in selected}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            prefix = raw.partition(b" ")[0]
            if prefix not in wanted:
                continue
            fields = raw.split()
            qid, docid, rank = wanted[prefix], fields[2].decode(), int(fields[3])
            if rank <= 10:
                result[qid]["top10"].append(
                    {"docid": docid, "rank": rank, "score": float(fields[4])}
                )
            if qrels[qid].get(docid, 0) > 0:
                result[qid]["positive_ranks"][docid] = rank
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"runハッシュ不一致: {path}")
    return result


def prepare(names, focus="improved"):
    OUT.mkdir(parents=True, exist_ok=True)
    population = {}
    for name in names:
        root = Path("results") / name
        meta = read(root / f"{QE}.run.json")
        baseline_meta = read(root / "bm25.run.json")
        bm, qe = (
            read(root / "bm25.run.metrics.json"),
            read(root / f"{QE}.run.metrics.json"),
        )
        for key in ("query_ids", "queries", "qrels", "index", "k1", "b", "top_k"):
            if meta[key] != baseline_meta[key]:
                raise ValueError(f"基本条件が不一致: {name}/{key}")
        if (meta["k"], meta["expansion_weight"], meta["weighting"]) != (
            5,
            1,
            "splade",
        ) or meta.get("expansion_filter", {}).get("max_df_ratio") is not None:
            raise ValueError("元の固定設定QEではありません")
        rows = {}
        for qid in bm["per_query"]:
            b, p = bm["per_query"][qid]["ndcg@10"], qe["per_query"][qid]["ndcg@10"]
            query = meta["queries"][qid]
            delta = p - b
            rows[qid] = {
                "query": query,
                "bm25_ndcg": b,
                "qe_ndcg": p,
                "delta": delta,
                "group": "improved"
                if delta > 1e-12
                else "worsened"
                if delta < -1e-12
                else "unchanged",
                "high_gain": delta >= 0.5 - 1e-12,
                "high_loss": delta <= -0.5 + 1e-12,
                "original_wordpiece_tokens": meta["per_query"][qid][
                    "original_token_count"
                ]
                - 2,
                "truncated": meta["per_query"][qid]["truncated"],
                "definition_query": bool(
                    re.search(
                        r"\b(?:what (?:is|are)|definition|meaning|define)\b",
                        query,
                        re.IGNORECASE,
                    )
                ),
                "contains_digit": bool(re.search(r"\d", query)),
                "expansion_terms": meta["per_query"][qid]["expansion_terms"],
                "selection_reasons": [],
            }
        improved = sorted(
            (q for q in rows if rows[q]["delta"] > 1e-12),
            key=lambda q: (-rows[q]["delta"], q),
        )
        worsened = sorted(
            (q for q in rows if rows[q]["delta"] < -1e-12),
            key=lambda q: (rows[q]["delta"], q),
        )
        for q in (improved if focus == "improved" else worsened)[:5]:
            rows[q]["selection_reasons"].append(f"top5_{focus}")
        for q, row in rows.items():
            if row["high_gain" if focus == "improved" else "high_loss"]:
                row["selection_reasons"].append(
                    "delta_at_least_0.5"
                    if focus == "improved"
                    else "delta_at_most_minus_0.5"
                )
        rng = random.Random(SEED)
        for group, ids in (
            ("random_improved", improved),
            ("random_worsened", worsened),
            (
                "random_unchanged_with_headroom",
                [
                    q
                    for q in rows
                    if rows[q]["group"] == "unchanged"
                    and rows[q]["bm25_ndcg"] < 1 - 1e-12
                ],
            ),
        ):
            for q in rng.sample(sorted(ids), min(5, len(ids))):
                rows[q]["selection_reasons"].append(group)
        for q in (worsened if focus == "improved" else improved)[:3]:
            rows[q]["selection_reasons"].append(
                "top3_worsened" if focus == "improved" else "top3_improved"
            )
        selected = {q for q, row in rows.items() if row["selection_reasons"]}
        ranks_b = selected_rankings(
            root / "bm25.run", selected, meta["qrels"], baseline_meta["run_sha256"]
        )
        ranks_q = selected_rankings(
            root / f"{QE}.run", selected, meta["qrels"], meta["run_sha256"]
        )
        cases = {}
        for q in sorted(selected):
            row = rows[q]
            b, p = ranks_b[q], ranks_q[q]
            if (
                abs(
                    ndcg_at_k([h["docid"] for h in b["top10"]], meta["qrels"][q])
                    - row["bm25_ndcg"]
                )
                > 1e-12
                or abs(
                    ndcg_at_k([h["docid"] for h in p["top10"]], meta["qrels"][q])
                    - row["qe_ndcg"]
                )
                > 1e-12
            ):
                raise ValueError(f"保存順位と評価値が不一致: {name}/{q}")
            candidates = []
            for docid, grade in meta["qrels"][q].items():
                if grade <= 0:
                    continue
                br, pr = b["positive_ranks"].get(docid), p["positive_ranks"].get(docid)
                dcg_b = grade / math.log2(br + 1) if br and br <= 10 else 0
                dcg_q = grade / math.log2(pr + 1) if pr and pr <= 10 else 0
                candidates.append((dcg_q - dcg_b, docid))
            focal = None
            if candidates:
                focal = (min(candidates) if row["delta"] < 0 else max(candidates))[1]
            cases[q] = {**row, "baseline": b, "qe": p, "focal_relevant_docid": focal}
        write_json(
            OUT / f"{name}-prepared.json",
            {
                "dataset": name,
                "cases": cases,
                "baseline_run_sha256": baseline_meta["run_sha256"],
                "qe_run_sha256": meta["run_sha256"],
            },
        )
        population[name] = {
            "queries": rows,
            "count": len(rows),
            "high_gain_count": sum(r["high_gain"] for r in rows.values()),
            "high_loss_count": sum(r["high_loss"] for r in rows.values()),
            "delta_at_least_0.25_count": sum(
                r["delta"] >= 0.25 - 1e-12 for r in rows.values()
            ),
            "selected_count": len(cases),
        }
        print(
            name,
            {k: v for k, v in population[name].items() if k != "queries"},
            flush=True,
        )
    write_json(
        OUT / "population.json",
        {
            "focus": focus,
            "seed": SEED,
            "high_gain_definition": "nDCG@10(QE)-nDCG@10(BM25) >= 0.5",
            "datasets": population,
        },
    )


def enrich(names):
    import jnius_config

    jnius_config.add_options("-Xmx512m", "-XX:ActiveProcessorCount=2")
    from pyserini.pyclass import autoclass  # noqa: I001
    from pyserini.search.lucene import JBagOfWordsQueryGenerator, LuceneSearcher
    from jnius import cast

    for name in names:
        out = OUT / f"{name}-enriched.json"
        if out.exists():
            print("REUSE", out, flush=True)
            continue
        prepared = read(OUT / f"{name}-prepared.json")
        meta = read(Path("results") / name / f"{QE}.run.json")
        searcher = LuceneSearcher(meta["index_path"])
        analyzer = configure_bm25(searcher, meta["k1"], meta["b"])
        native = autoclass("org.apache.lucene.search.IndexSearcher")(
            searcher.index_reader.reader
        )
        native.setSimilarity(searcher.object.get_similarity())
        term_query = autoclass("org.apache.lucene.search.TermQuery")
        term_class = autoclass("org.apache.lucene.index.Term")

        def score(query, internal_id, native=native):
            return float(
                native.explain(
                    cast("org.apache.lucene.search.Query", query), int(internal_id)
                )
                .getValue()
                .doubleValue()
            )

        max_error = 0
        for number, (qid, case) in enumerate(prepared["cases"].items(), 1):
            terms = [ExpansionTerm(**t) for t in case["expansion_terms"]]
            original = JBagOfWordsQueryGenerator().buildQuery(
                "contents", analyzer.analyzer, case["query"]
            )
            documents = {}
            # 正例の前後関係と競合文書を読めるよう、両手法の上位10件を保存する。
            ids = {
                h["docid"]
                for method in ("baseline", "qe")
                for h in case[method]["top10"]
            }
            if case["focal_relevant_docid"]:
                ids.add(case["focal_relevant_docid"])
            for docid in sorted(ids):
                internal = (
                    searcher.index_reader.convert_collection_docid_to_internal_docid(
                        docid
                    )
                )
                if internal < 0:
                    raise ValueError(f"文書が索引にありません: {name}/{docid}")
                raw = searcher.doc(docid).raw()
                try:
                    parsed = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    parsed = {"contents": raw}
                base = score(original, internal)
                contributions = [
                    {
                        **asdict(t),
                        "df": searcher.index_reader.get_term_counts(
                            t.term, analyzer=None
                        )[0],
                        "contribution": t.weight
                        * score(term_query(term_class("contents", t.term)), internal),
                    }
                    for t in terms
                ]
                grade = meta["qrels"][qid].get(docid)
                documents[docid] = {
                    "document": parsed,
                    "grade": grade,
                    "judgment": "unjudged"
                    if grade is None
                    else "relevant"
                    if grade > 0
                    else "judged_nonpositive",
                    "base_score": base,
                    "expansion_contributions": contributions,
                    "qe_score": base + sum(t["contribution"] for t in contributions),
                }
            for method, field in (("baseline", "base_score"), ("qe", "qe_score")):
                for hit in case[method]["top10"]:
                    error = abs(hit["score"] - documents[hit["docid"]][field])
                    max_error = max(max_error, error)
                    if error > 0.002:
                        raise ValueError(f"スコア分解不一致: {name}/{qid}/{error}")
            case["documents"] = documents
            if any(
                reason in case["selection_reasons"]
                for reason in ("top5_improved", "top5_worsened")
            ):
                full = search_query(
                    searcher,
                    build_expanded_query(case["query"], analyzer, terms, 1),
                    qid,
                    10,
                    exclude_self_match=DATASETS[name].exclude_self_match,
                )
                if [h.docid for h in full] != [h["docid"] for h in case["qe"]["top10"]]:
                    raise ValueError(f"上位10件が再現できません: {name}/{qid}")
                case["leave_one_out"] = []
                for removed in terms:
                    remaining = [t for t in terms if t.term != removed.term]
                    hits = search_query(
                        searcher,
                        build_expanded_query(case["query"], analyzer, remaining, 1),
                        qid,
                        10,
                        exclude_self_match=DATASETS[name].exclude_self_match,
                    )
                    ndcg = ndcg_at_k([h.docid for h in hits], meta["qrels"][qid])
                    case["leave_one_out"].append(
                        {
                            "removed_term": removed.term,
                            "source_token": removed.source_token,
                            "ndcg": ndcg,
                            "delta_from_full_qe": ndcg - case["qe_ndcg"],
                            "weights_renormalized": False,
                            "replacement_terms_added": False,
                        }
                    )
            if number % 10 == 0 or number == len(prepared["cases"]):
                print(name, f"{number}/{len(prepared['cases'])}", flush=True)
        searcher.close()
        prepared.update(
            max_score_decomposition_error=max_error,
            implementation_sha256=file_hash(Path(__file__)),
        )
        write_json(out, prepared)


def summarize(names):
    """大幅改善の順位上昇・少数語への集中・削除診断を集計する。"""
    source_population = read(OUT / "population.json")
    if source_population.get("focus") == "worsened":
        return summarize_losses(names)
    population = source_population["datasets"]
    results, table = {}, []
    for name in names:
        record = read(OUT / f"{name}-enriched.json")
        cases = record["cases"]
        high = [c for c in cases.values() if c["high_gain"]]
        top = [c for c in cases.values() if "top5_improved" in c["selection_reasons"]]
        focal_old_ranks = [
            c["baseline"]["positive_ranks"].get(c["focal_relevant_docid"]) for c in high
        ]
        qe_top10_positive = [
            (c, d)
            for c in high
            for d, rank in c["qe"]["positive_ranks"].items()
            if rank <= 10
        ]
        eligible = [
            r
            for r in population[name]["queries"].values()
            if r["bm25_ndcg"] <= 0.5 + 1e-12
        ]
        length_strata = []
        for low, upper in ((1, 6), (7, 12), (13, 100000)):
            subset = [
                r for r in eligible if low <= r["original_wordpiece_tokens"] <= upper
            ]
            length_strata.append(
                {
                    "token_low": low,
                    "token_high": upper,
                    "eligible_n": len(subset),
                    "high_gain_n": sum(r["high_gain"] for r in subset),
                }
            )
        summary = {
            "all_queries": population[name]["count"],
            "selected_queries": len(cases),
            "high_gain_queries": len(high),
            "high_gain_bm25_zero": sum(c["bm25_ndcg"] == 0 for c in high),
            "high_gain_focal_rank3_to_rank1": sum(
                c["baseline"]["positive_ranks"].get(c["focal_relevant_docid"]) == 3
                and c["qe"]["positive_ranks"].get(c["focal_relevant_docid"]) == 1
                for c in high
            ),
            "high_gain_all_known_positives_in_qe_top10": len(qe_top10_positive),
            "high_gain_known_positives_in_qe_top10_not_in_bm25_1000": sum(
                d not in c["baseline"]["positive_ranks"] for c, d in qe_top10_positive
            ),
            "high_gain_focal_original_score_zero": sum(
                c["documents"][c["focal_relevant_docid"]]["base_score"] <= 0
                for c in high
            ),
            "high_gain_focal_only_one_nonzero_added_term": sum(
                sum(
                    t["contribution"] > 1e-12
                    for t in c["documents"][c["focal_relevant_docid"]][
                        "expansion_contributions"
                    ]
                )
                == 1
                for c in high
            ),
            "high_gain_focal_old_rank_median": median(focal_old_ranks)
            if high
            else None,
            "high_gain_focal_old_rank_max": max(focal_old_ranks) if high else None,
            "top5_queries_checked_by_ablation": len(top),
            "top5_at_least_one_removal_lowers_qe_ndcg": sum(
                any(t["ndcg"] < c["qe_ndcg"] - 1e-12 for t in c["leave_one_out"])
                for c in top
            ),
            "top5_at_least_one_removal_returns_to_baseline_or_below": sum(
                any(t["ndcg"] <= c["bm25_ndcg"] + 1e-12 for t in c["leave_one_out"])
                for c in top
            ),
            "top5_highest_splade_weight_term_has_zero_focal_contribution": sum(
                c["documents"][c["focal_relevant_docid"]]["expansion_contributions"][0][
                    "contribution"
                ]
                == 0
                for c in top
            ),
            "eligible_bm25_at_most_0.5_by_length": length_strata,
            "max_score_decomposition_error": record["max_score_decomposition_error"],
            "enriched_sha256": file_hash(OUT / f"{name}-enriched.json"),
        }
        results[name] = summary
        for qid, case in cases.items():
            f = case["focal_relevant_docid"]
            doc = case["documents"].get(f)
            additions = [] if doc is None else doc["expansion_contributions"]
            table.append(
                {
                    "dataset": name,
                    "qid": qid,
                    "query": case["query"],
                    "selection_reasons": ";".join(case["selection_reasons"]),
                    "baseline_ndcg": case["bm25_ndcg"],
                    "qe_ndcg": case["qe_ndcg"],
                    "delta": case["delta"],
                    "focal_relevant_docid": f,
                    "focal_baseline_rank": case["baseline"]["positive_ranks"].get(f),
                    "focal_qe_rank": case["qe"]["positive_ranks"].get(f),
                    "focal_added_terms_with_nonzero_contribution": ";".join(
                        f"{t['source_token']}:{t['contribution']:.6f}"
                        for t in additions
                        if t["contribution"] > 0
                    ),
                    "leave_one_out_ndcg": ";".join(
                        f"{t['source_token']}:{t['ndcg']:.6f}"
                        for t in case.get("leave_one_out", [])
                    ),
                }
            )
        print(name, summary, flush=True)
    write_json(
        OUT / "summary.json",
        {
            "scope": "post-hoc exploratory diagnosis; selected cases are not an unbiased effectiveness sample",
            "high_gain_definition": "delta nDCG@10 >= 0.5; extra top5 cases per dataset examined separately",
            "focal_definition": "known relevant document with largest DCG gain (or largest loss in worsened cases)",
            "ablation": "each term removed separately; remaining weights unchanged; no replacement terms",
            "seed": SEED,
            "datasets": results,
            "implementation_sha256": file_hash(Path(__file__)),
        },
    )
    with (OUT / "case-index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def summarize_losses(names):
    results, table = {}, []
    extra_ablations = (
        read(OUT / "high-loss-ablation.json")["datasets"]
        if (OUT / "high-loss-ablation.json").exists()
        else {}
    )
    for name in names:
        record = read(OUT / f"{name}-enriched.json")
        high = [c for c in record["cases"].values() if c["high_loss"]]
        top = [
            c
            for c in record["cases"].values()
            if "top5_worsened" in c["selection_reasons"]
        ]
        summary = {
            "selected_queries": len(record["cases"]),
            "high_loss_queries": len(high),
            "high_loss_focal_relevant_gets_no_boost": sum(
                sum(
                    t["contribution"]
                    for t in c["documents"][c["focal_relevant_docid"]][
                        "expansion_contributions"
                    ]
                )
                < 1e-12
                for c in high
            ),
            "high_loss_baseline_ndcg_one": sum(c["bm25_ndcg"] == 1 for c in high),
            "high_loss_qe_ndcg_zero": sum(c["qe_ndcg"] == 0 for c in high),
            "top5_ablation_queries": len(top),
            "top5_a_removal_improves_qe": sum(
                any(a["ndcg"] > c["qe_ndcg"] + 1e-12 for a in c["leave_one_out"])
                for c in top
            ),
            "top5_a_removal_recovers_baseline": sum(
                any(a["ndcg"] >= c["bm25_ndcg"] - 1e-12 for a in c["leave_one_out"])
                for c in top
            ),
            "max_score_decomposition_error": record["max_score_decomposition_error"],
            "enriched_sha256": file_hash(OUT / f"{name}-enriched.json"),
        }
        losses = extra_ablations.get(name, {})
        if losses:
            summary.update(
                high_loss_ablation_queries=len(losses),
                high_loss_a_removal_improves_qe=sum(
                    any(a["ndcg"] > cases["qe_ndcg"] + 1e-12 for a in losses[qid])
                    for qid, cases in record["cases"].items()
                    if qid in losses
                ),
                high_loss_a_removal_recovers_baseline=sum(
                    any(a["ndcg"] >= cases["bm25_ndcg"] - 1e-12 for a in losses[qid])
                    for qid, cases in record["cases"].items()
                    if qid in losses
                ),
            )
        results[name] = summary
        for qid, c in record["cases"].items():
            f = c["focal_relevant_docid"]
            table.append(
                {
                    "dataset": name,
                    "qid": qid,
                    "query": c["query"],
                    "selection_reasons": ";".join(c["selection_reasons"]),
                    "bm25_ndcg": c["bm25_ndcg"],
                    "qe_ndcg": c["qe_ndcg"],
                    "delta": c["delta"],
                    "focal_docid": f,
                    "focal_baseline_rank": c["baseline"]["positive_ranks"].get(f),
                    "focal_qe_rank": c["qe"]["positive_ranks"].get(f),
                    "leave_one_out_ndcg": ";".join(
                        f"{a['source_token']}:{a['ndcg']:.6f}"
                        for a in c.get("leave_one_out", [])
                    ),
                }
            )
        print(name, summary, flush=True)
    write_json(
        OUT / "summary.json",
        {
            "scope": "exploratory post-hoc diagnosis; not a validated deletion policy",
            "high_loss_definition": "QE nDCG@10 - BM25 nDCG@10 <= -0.5",
            "ablation": "remove one term at a time, retain all other weights, no replacement",
            "datasets": results,
            "implementation_sha256": file_hash(Path(__file__)),
        },
    )
    with (OUT / "case-index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def ablate_losses(names):
    """大幅悪化38件すべてに同じ非再正規化の語削除を適用する。"""
    import jnius_config

    jnius_config.add_options("-Xmx512m", "-XX:ActiveProcessorCount=2")
    from pyserini.search.lucene import LuceneSearcher

    results = {}
    for name in names:
        record = read(OUT / f"{name}-enriched.json")
        cases = {q: c for q, c in record["cases"].items() if c["high_loss"]}
        if not cases:
            continue
        meta = read(Path("results") / name / f"{QE}.run.json")
        searcher = LuceneSearcher(meta["index_path"])
        analyzer = configure_bm25(searcher, meta["k1"], meta["b"])
        results[name] = {}
        for qid, case in cases.items():
            if "leave_one_out" in case:
                results[name][qid] = case["leave_one_out"]
                continue
            terms = [ExpansionTerm(**t) for t in case["expansion_terms"]]
            full = search_query(
                searcher,
                build_expanded_query(case["query"], analyzer, terms, 1),
                qid,
                10,
                exclude_self_match=DATASETS[name].exclude_self_match,
            )
            if [h.docid for h in full] != [h["docid"] for h in case["qe"]["top10"]]:
                raise ValueError(f"上位10件が再現できません: {name}/{qid}")
            rows = []
            for removed in terms:
                hits = search_query(
                    searcher,
                    build_expanded_query(
                        case["query"],
                        analyzer,
                        [t for t in terms if t.term != removed.term],
                        1,
                    ),
                    qid,
                    10,
                    exclude_self_match=DATASETS[name].exclude_self_match,
                )
                ndcg = ndcg_at_k([h.docid for h in hits], meta["qrels"][qid])
                rows.append(
                    {
                        "removed_term": removed.term,
                        "source_token": removed.source_token,
                        "ndcg": ndcg,
                        "delta_from_full_qe": ndcg - case["qe_ndcg"],
                        "weights_renormalized": False,
                        "replacement_terms_added": False,
                    }
                )
            results[name][qid] = rows
        searcher.close()
        print("High-loss ablation complete", name, len(cases), flush=True)
    write_json(
        OUT / "high-loss-ablation.json",
        {
            "datasets": results,
            "scope": "oracle post-hoc diagnosis, not an implementable label-free deletion policy",
            "implementation_sha256": file_hash(Path(__file__)),
        },
    )


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "enrich", "summarize", "ablate-losses")
    )
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--focus", choices=("improved", "worsened"), default="improved")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    OUT = args.output_dir or (
        Path("results/qe-losses-20261203") if args.focus == "worsened" else OUT
    )
    names = args.dataset or [
        "scifact",
        "fiqa",
        "arguana",
        "quora",
        "nfcorpus",
        "msmarco",
    ]
    if args.stage == "prepare":
        prepare(names, args.focus)
    else:
        {"enrich": enrich, "summarize": summarize, "ablate-losses": ablate_losses}[
            args.stage
        ](names)


if __name__ == "__main__":
    main()
