import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from pyserini.pyclass import autoclass


class BM25:
    def __init__(self, tokenizer, index_dir: Path, k1=1.2, b=0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab_size = len(tokenizer)

        utils = autoclass("io.anserini.index.IndexReaderUtils")
        self.reader = utils.getReader(str(index_dir))
        self.term = autoclass("org.apache.lucene.index.Term")

        analyzer_cls = autoclass("io.anserini.analysis.DefaultEnglishAnalyzer")
        self.analyzer = analyzer_cls.newDefaultInstance()
        self.analyze = autoclass("io.anserini.analysis.AnalyzerUtils").analyze

        self.n = self.reader.getDocCount("contents")
        self.avgdl = self.reader.getSumTotalTermFreq("contents") / self.n

        self.ids_by_term = defaultdict(list)
        self.term_by_id = {}
        special_ids = set(tokenizer.all_special_ids)

        for token, token_id in tokenizer.get_vocab().items():
            if token_id in special_ids or token.startswith(("##", "[")):
                continue

            terms = self.tokenize(token)
            if len(terms) == 1:
                term = terms[0]
                self.ids_by_term[term].append(token_id)
                self.term_by_id[token_id] = term

    def tokenize(self, text):
        return list(self.analyze(self.analyzer, text).toArray())

    @lru_cache(maxsize=32768)
    def idf(self, term):
        df = self.reader.docFreq(self.term("contents", term))
        return math.log1p((self.n - df + 0.5) / (df + 0.5))

    def encode(self, text):
        terms = self.tokenize(text)
        counts = Counter(terms)
        length_norm = self.k1 * (
            1 - self.b + self.b * len(terms) / self.avgdl
        )

        vector = torch.zeros(self.vocab_size)

        for term, tf in counts.items():
            token_ids = self.ids_by_term.get(term)
            if token_ids:
                weight = self.idf(term) * tf / (tf + length_norm)
                vector[token_ids] = weight

        return vector

    def close(self):
        self.analyzer.close()
        self.reader.close()
