"""新しい語を追加せず、元クエリの表記に一致したSPLADE語だけをboostする。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from splade_qe import ExpansionTerm, Weighting
from splade_query import SparseQuery

if TYPE_CHECKING:
    from pyserini.analysis import Analyzer
    from pyserini.index.lucene import LuceneIndexReader


@dataclass(frozen=True)
class OriginalTermSelection:
    """全原文の非stem語、索引語、実際に一致した表記とboost対象。"""

    surface_terms: list[str]
    original_index_terms: list[str]
    matched_surface_terms: list[str]
    terms: list[ExpansionTerm]


def select_original_terms(
    encoded: SparseQuery,
    surface_analyzer: Analyzer,
    index_analyzer: Analyzer,
    reader: LuceneIndexReader,
) -> OriginalTermSelection:
    """表記一致を先に判定し、索引への変換後に最大値集約・L1正規化する。

    surface_analyzerはstemmingなし・既定stopwordsあり。モデルの生の
    WordPiece表記と、原文の非stem語が完全一致する候補だけを使う。
    特殊token・継続部分語・非正重みを除外し、原文全体との一致を判定する。
    したがってモデル入力の切り詰め後に見えない元語も、出力にあれば対象。
    一致後に検索と同じアナライザへ通し、元クエリにある1索引語だけを許可する。
    同じstemへの重複は最大重みで集約。top-k選択やDF上限は設けない。
    """
    surfaces = set(surface_analyzer.analyze(encoded.query))
    original = set(index_analyzer.analyze(encoded.query))
    merged = {}
    matched = set()
    for candidate in encoded.terms:
        if not math.isfinite(candidate.weight):
            raise ValueError("SPLADE候補の重みが非有限です")
        if (
            candidate.weight <= 0
            or candidate.is_special
            or candidate.token.startswith("##")
            or candidate.token not in surfaces
        ):
            continue
        analyzed = index_analyzer.analyze(candidate.token)
        if len(analyzed) != 1 or analyzed[0] not in original:
            continue
        term = analyzed[0]
        df, _ = reader.get_term_counts(term, analyzer=None)
        if not df:
            continue
        matched.add(candidate.token)
        previous = merged.get(term)
        value = (candidate.weight, candidate.token)
        if previous is None or (-value[0], value[1]) < (-previous[0], previous[1]):
            merged[term] = value
    selected = sorted(merged.items(), key=lambda item: (-item[1][0], item[0]))
    total = sum(weight for _, (weight, _) in selected)
    terms = [
        ExpansionTerm(term, token, weight, weight / total)
        for term, (weight, token) in selected
    ]
    return OriginalTermSelection(
        sorted(surfaces), sorted(original), sorted(matched), terms
    )


def apply_weighting(
    terms: list[ExpansionTerm], weighting: Weighting
) -> list[ExpansionTerm]:
    """SPLADE重みと均等重みで同じ索引語集合・合計重み1を維持する。"""
    if weighting not in ("splade", "uniform"):
        raise ValueError(f"未知の重み方式: {weighting}")
    if weighting == "splade":
        return list(terms)
    return [replace(term, weight=1 / len(terms)) for term in terms]
