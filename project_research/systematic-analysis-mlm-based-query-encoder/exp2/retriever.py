import json
from collections.abc import Sequence
from typing import Protocol

import torch
from pyserini.pyclass import autoclass

from exp2.bm25 import BM25


class Retriever(Protocol):
    def prepare(self, doc_ids: Sequence[Sequence[int]]) -> torch.Tensor:
        """Return fixed document vectors of shape [batch, documents, vocabulary]."""
        ...


class BM25Retriever:
    def __init__(self, bm25: BM25):
        self.bm25 = bm25
        self.utils = autoclass("io.anserini.index.IndexReaderUtils")

    def encode_document(self, doc_id: int) -> torch.Tensor:
        raw = self.utils.documentRaw(self.bm25.reader, str(doc_id))
        if raw is None:
            raise KeyError(f"Document not found: {doc_id}")
        return self.bm25.encode(json.loads(raw)["contents"])

    def prepare(self, doc_ids: Sequence[Sequence[int]]) -> torch.Tensor:
        return torch.stack([
            torch.stack([self.encode_document(pid) for pid in group])
            for group in doc_ids
        ])
