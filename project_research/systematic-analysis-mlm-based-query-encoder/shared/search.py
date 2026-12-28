from collections.abc import Iterable, Mapping
from pathlib import Path

from pyserini.pyclass import JArrayList, JHashMap, JInt, autoclass

from shared.metrics import Run

type QueryVector = Mapping[str, int]

class ImpactSearcher:
    def __init__(self, index_dir: Path) -> None:
        searcher_cls = autoclass("io.anserini.search.SimpleImpactSearcher")
        self._searcher = searcher_cls(str(index_dir))

    def search(self, vector: QueryVector, *, k: int = 10) -> list[str]:
        if k < 1:
            raise ValueError("k must be positive")
        if not vector:
            return []

        query = JHashMap()
        for token, weight in vector.items():
            if weight > 0:
                query.put(token, JInt(weight))

        if query.isEmpty():
            return []

        hits = self._searcher.search(query, k)
        return [hit.docid for hit in hits]

    def search_all(
        self,
        queries: Iterable[tuple[str, QueryVector]],
        *,
        k: int = 10,
    ) -> Run:
        return {
            query_id: self.search(vector, k=k)
            for query_id, vector in queries
        }

    def search_all_in_batch(
        self,
        queries: Iterable[tuple[str, QueryVector]],
        *,
        k: int = 10,
        threads: int = 4,
    ) -> Run:
        if k < 1 or threads < 1:
            raise ValueError("k and threads must be positive")

        vectors = JArrayList()
        query_ids = JArrayList()
        run: dict[str, list[str]] = {}

        for query_id, vector in queries:
            query = JHashMap()
            for token, weight in vector.items():
                if weight > 0:
                    query.put(token, JInt(weight))

            if query.isEmpty():
                run[query_id] = []
                continue

            vectors.add(query)
            query_ids.add(query_id)

        if not vectors.isEmpty():
            results = self._searcher.batch_search(
                vectors, query_ids, k, threads
            )
            for entry in results.entrySet().toArray():
                run[entry.getKey()] = [hit.docid for hit in entry.getValue()]

        return run

    def close(self) -> None:
        self._searcher.close()

