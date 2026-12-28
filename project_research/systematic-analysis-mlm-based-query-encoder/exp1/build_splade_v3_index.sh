#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname -- "$EXP_DIR")"
DOCS_DIR="$PROJECT_DIR/dataset/msmarco/data/splade-v3/msmarco-passage-splade-v3"
INDEX_DIR="$EXP_DIR/indexes/splade-v3"
PYTHON="$PROJECT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    printf 'Python environment missing: %s\n' "$PYTHON" >&2
    exit 1
fi
if [[ -e "$INDEX_DIR" || -L "$INDEX_DIR" ]]; then
    printf 'Index path already exists: %s\n' "$INDEX_DIR" >&2
    exit 1
fi

for shard in "$DOCS_DIR"/docs{00..08}.jsonl; do
    if [[ ! -r "$shard" || ! -s "$shard" ]]; then
        printf 'Missing or empty document shard: %s\n' "$shard" >&2
        exit 1
    fi
done

mkdir -p -- "$(dirname -- "$INDEX_DIR")"
BUILD_DIR="$(mktemp -d -- "$INDEX_DIR.build.XXXXXXXX")"
trap 'rm -rf -- "$BUILD_DIR"' EXIT

# Use the indexer's Java entry point through Pyserini without loading
# Pyserini's remote catalog of prebuilt indexes.
"$PYTHON" - "$DOCS_DIR" "$BUILD_DIR" <<'PYINDEX'
import sys

from pyserini.pyclass import autoclass

docs_dir, build_dir = sys.argv[1:]
autoclass("io.anserini.index.IndexCollection").main([
    "-collection", "JsonVectorCollection",
    "-input", docs_dir,
    "-index", build_dir,
    "-generator", "DefaultLuceneDocumentGenerator",
    "-threads", "1",
    "-impact",
    "-pretokenized",
])

utils = autoclass("io.anserini.index.IndexReaderUtils")
reader = utils.getReader(build_dir)
try:
    count = reader.numDocs()
    if count != 8_841_823:
        raise SystemExit(f"Expected 8,841,823 documents, indexed {count:,}")
finally:
    reader.close()
PYINDEX

mv -nT -- "$BUILD_DIR" "$INDEX_DIR"
if [[ -d "$BUILD_DIR" ]]; then
    printf 'Index path appeared during the build: %s\n' "$INDEX_DIR" >&2
    exit 1
fi
printf 'Index ready: %s\n' "$INDEX_DIR"
