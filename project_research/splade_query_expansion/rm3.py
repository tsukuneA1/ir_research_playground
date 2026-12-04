"""保存済みBM25の上位文書から、AnseriniのRM3で重み付きクエリを生成する。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from bm25_baseline import Hit, search_query

if TYPE_CHECKING:
    from pyserini.analysis import Analyzer
    from pyserini.search.lucene import JQuery, LuceneSearcher


@dataclass(frozen=True)
class Rm3Term:
    """RM3が出した索引語と、元クエリとの混合後の重み。"""

    term: str
    weight: float


@dataclass(frozen=True)
class Rm3Feedback:
    """自然文クエリ、使用したBM25文書とスコア、混合後の全索引語。"""

    query: str
    documents: list[Hit]
    terms: list[Rm3Term]


def validate_parameters(
    fb_docs: int, fb_terms: int, original_query_weight: float
) -> None:
    """文書数・語数が正、元クエリ混合重みが有限で0以上1以下かを検証する。"""
    if fb_docs < 1 or fb_terms < 1:
        raise ValueError("fb_docsとfb_termsは正の整数にしてください")
    if not math.isfinite(original_query_weight) or not 0 <= original_query_weight <= 1:
        raise ValueError("元クエリ混合重みは有限で0以上1以下にしてください")


def validate_feedback(
    documents: Sequence[Hit], qid: str, exclude_self_match: bool
) -> None:
    """PRF文書の重複・不正スコア・指定時の自己一致を拒否する。正解ラベルは参照しない。"""
    if len({hit.docid for hit in documents}) != len(documents):
        raise ValueError("フィードバック文書が重複しています")
    if any(not math.isfinite(hit.score) or hit.score < 0 for hit in documents):
        raise ValueError("フィードバックスコアは有限の非負値にしてください")
    if exclude_self_match and any(hit.docid == qid for hit in documents):
        raise ValueError("自己一致文書をフィードバックには使えません")


def build_rm3_query(terms: Sequence[Rm3Term]) -> JQuery:
    """混合済みRM3重みをそのままLuceneに渡し、再stemmingや再正規化を行わない。"""
    from pyserini.pyclass import autoclass

    builder = autoclass("org.apache.lucene.search.BooleanQuery$Builder")()
    should = autoclass("org.apache.lucene.search.BooleanClause$Occur").SHOULD
    term_class = autoclass("org.apache.lucene.index.Term")
    term_query = autoclass("org.apache.lucene.search.TermQuery")
    boost_query = autoclass("org.apache.lucene.search.BoostQuery")
    for item in terms:
        if not math.isfinite(item.weight) or item.weight < 0:
            raise ValueError("RM3重みは有限の非負値にしてください")
        builder.add(
            boost_query(term_query(term_class("contents", item.term)), item.weight),
            should,
        )
    return builder.build()


class Rm3Retriever:
    """Anseriniの公開RM3実装と、既存のBM25検索・同点処理をつなぐ。"""

    def __init__(
        self,
        searcher: LuceneSearcher,
        analyzer: Analyzer,
        *,
        fb_docs: int = 10,
        fb_terms: int = 10,
        original_query_weight: float = 0.5,
    ) -> None:
        """共通の索引・前処理・BM25設定を使い、RM3と語モデル推定用の検索器を用意する。"""
        validate_parameters(fb_docs, fb_terms, original_query_weight)
        from pyserini.pyclass import autoclass

        self.searcher = searcher
        self.analyzer = analyzer
        self.fb_docs = fb_docs
        self.reader = searcher.index_reader.reader
        self.model_searcher = autoclass("org.apache.lucene.search.IndexSearcher")(
            self.reader
        )
        self.model_searcher.setSimilarity(searcher.object.get_similarity())
        self.reranker = autoclass("io.anserini.rerank.lib.Rm3Reranker")(
            analyzer.analyzer,
            None,
            "contents",
            fb_terms,
            fb_docs,
            original_query_weight,
            False,
            True,
        )
        # 最終検索にRM3を二重適用しない。
        searcher.unset_rm3()

    def estimate_feedback(
        self,
        query: str,
        qid: str,
        documents: Sequence[Hit],
        *,
        exclude_self_match: bool,
    ) -> Rm3Feedback:
        """既存BM25の上位文書をAnseriniへ渡し、混合済みの語モデルを取得する。

        文書の選別・自己一致除外はBM25 run側で完了していることを要求する。
        コーパス統計・文書ベクトルからのPRF重み計算はAnseriniに任せる。
        公開rerank APIは重み取得時に再検索も行うため、この検索だけhits=1にする。
        返された1文書は使わず、feedbackTermsを使って後段で全コーパスを再検索する。
        hitsは語モデルの推定には関与しない。関連度ラベルは引数にも持たない。
        documentsのスコアは保存済みBM25の丸め・同点調整後の値を使う。
        そのため、未丸めスコアを使う標準RM3の内部呼び出しとは微小な数値差があり得る。
        """
        from pyserini.pyclass import JArrayList, autoclass
        from pyserini.search.lucene import JBagOfWordsQueryGenerator

        selected = list(documents[: self.fb_docs])
        validate_feedback(selected, qid, exclude_self_match)
        internal = [
            self.searcher.index_reader.convert_collection_docid_to_internal_docid(
                hit.docid
            )
            for hit in selected
        ]
        if any(docid < 0 for docid in internal):
            raise ValueError("フィードバック文書が索引にありません")
        score_doc = autoclass("org.apache.lucene.search.ScoreDoc")
        total_hits = autoclass("org.apache.lucene.search.TotalHits")(
            len(selected),
            autoclass("org.apache.lucene.search.TotalHits$Relation").EQUAL_TO,
        )
        top_docs = autoclass("org.apache.lucene.search.TopDocs")(
            total_hits,
            [
                score_doc(docid, hit.score)
                for docid, hit in zip(internal, selected, strict=True)
            ],
        )
        docs = autoclass("io.anserini.search.ScoredDocs").fromTopDocs(
            top_docs, self.model_searcher
        )
        tokens = JArrayList()
        for term in self.analyzer.analyze(query):
            tokens.add(term)
        original = JBagOfWordsQueryGenerator().buildQuery(
            "contents", self.analyzer.analyzer, query
        )
        args = autoclass("io.anserini.search.SearchCollection$Args")()
        args.hits = 1
        context = autoclass("io.anserini.rerank.RerankerContext")(
            self.model_searcher,
            qid,
            original,
            qid if exclude_self_match else None,
            query,
            tokens,
            None,
            args,
        )
        self.reranker.rerank(docs, context)
        if context.feedbackTerms is None:
            raise RuntimeError("AnseriniがRM3の語モデルを返しませんでした")
        terms = sorted(
            (
                Rm3Term(str(entry.getKey()), float(entry.getValue()))
                for entry in context.feedbackTerms.entrySet().toArray()
            ),
            key=lambda item: item.term,
        )
        return Rm3Feedback(query, selected, terms)

    def search(
        self,
        feedback: Rm3Feedback,
        qid: str,
        *,
        top_k: int = 1000,
        exclude_self_match: bool,
    ) -> tuple[str, list[Hit]]:
        """混合済みモデルで全コーパスを検索し、既存と同じ自己一致除外・同点処理を行う。"""
        query = build_rm3_query(feedback.terms)
        hits = search_query(
            self.searcher, query, qid, top_k, exclude_self_match=exclude_self_match
        )
        return query.toString(), hits
